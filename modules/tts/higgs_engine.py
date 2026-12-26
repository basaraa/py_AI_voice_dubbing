"""Local Higgs TTS 3 inference with Transformers."""

import os
from pathlib import Path

from modules.audio_utils import (
    convert_dubbing_reference,
    get_cached_tts_files,
    get_or_create_reference_transcription,
)
from modules.config import HIGGS_PRECISIONS, sf
from modules.ai_runtime import DEVICE, torch


HIGGS_MODEL = "multimodalart/higgs-audio-v3-tts-4b-transformers"
HIGGS_REVISION = "30f01593ee6a12efa586c92455afe4b76e45095d"
HIGGS_CODEC = "bosonai/higgs-audio-v2-tokenizer"
HIGGS_CODEC_REVISION = "815a03f1b57dcb5ae918db415f22cd0c8a6f0f54"

BOC_ID = 1024
EOC_ID = 1025


def _higgs_model_options(precision):
    """Choose the language model weights independently of the FP32 audio codec."""
    if precision not in HIGGS_PRECISIONS:
        raise ValueError(f"Unknown Higgs precision: {precision}")
    options = {"device_map": {"": DEVICE}, "dtype": torch.bfloat16}
    if DEVICE != "cuda":
        return options
    if not torch.cuda.is_bf16_supported():
        if precision == "BF16":
            raise RuntimeError("This GPU does not support BF16. Select NF4 under Higgs Precision.")
        options["dtype"] = torch.float16
    if precision == "NF4":
        from transformers import BitsAndBytesConfig

        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=options["dtype"],
        )
    return options


def load_higgs_model(log_cb=print, precision="NF4"):
    """Load Higgs TTS 3 at the selected precision and its native audio codec."""
    try:
        from transformers import AutoConfig, AutoTokenizer, HiggsAudioV2TokenizerModel
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        model_options = _higgs_model_options(precision)
    except ImportError as exc:
        raise RuntimeError(f"Higgs could not start. Check the startup package installation log. {exc}") from exc

    filenames = (
        "config.json", "configuration_higgs_multimodal_qwen3.py",
        "modeling_higgs_multimodal_qwen3.py", "tokenizer.json",
        "tokenizer_config.json", "model.safetensors",
    )
    assets = get_cached_tts_files(HIGGS_MODEL, filenames, log_cb, revision=HIGGS_REVISION)
    codec_assets = get_cached_tts_files(
        HIGGS_CODEC, ("config.json", "model.safetensors"), log_cb, revision=HIGGS_CODEC_REVISION,
    )

    model_dir = assets["config.json"].parent
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    mode = "4-bit NF4" if "quantization_config" in model_options else "BF16"
    log_cb(f"[Higgs TTS 3] Loading {mode} on {DEVICE.upper()}...")

    from transformers.utils import logging as hf_logging

    # Only the reviewed architecture at HIGGS_REVISION gets this exception.
    prev_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        config = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
        model_class = get_class_from_dynamic_module(
            "modeling_higgs_multimodal_qwen3.HiggsMultimodalQwen3ForConditionalGeneration",
            str(model_dir), local_files_only=True,
        )
        # The port uses the legacy list format. Transformers 5 expects target-to-source ties.
        model_class._tied_weights_keys = {"audio_head.weight": "audio_embedding.weight"}
        model, loading_info = model_class.from_pretrained(
            model_dir, config=config, local_files_only=True,
            use_safetensors=True, output_loading_info=True, **model_options,
        )
    finally:
        hf_logging.set_verbosity(prev_verbosity)
    missing = set(loading_info["missing_keys"]) - {"audio_head.weight"}
    if missing:
        raise RuntimeError(f"Higgs checkpoint did not load completely: {', '.join(sorted(missing)[:5])}.")
    model.eval()
    # Set the native codec directly so the port's lazy Hub loader is never used.
    model._audio_codec = HiggsAudioV2TokenizerModel.from_pretrained(
        codec_assets["config.json"].parent, local_files_only=True,
        use_safetensors=True, dtype=torch.float32, device_map={"": DEVICE},
    ).eval()
    return {"model": model, "tokenizer": tokenizer, "precision": precision,
            "ref_key": None, "ref_codes": None, "ref_text": None}


def _apply_delay_pattern(codes_tn):
    """Applies Higgs codebook delay pattern: [T, N] -> [T + N - 1, N]."""
    t_len, n_cb = codes_tn.shape
    out = torch.full((t_len + n_cb - 1, n_cb), EOC_ID, device=codes_tn.device, dtype=codes_tn.dtype)
    t_idx = torch.arange(t_len + n_cb - 1, device=codes_tn.device)
    for c in range(n_cb):
        out[t_idx < c, c] = BOC_ID
        out[c : c + t_len, c] = codes_tn[:, c]
    return out


def _reverse_delay_pattern(delayed_ln):
    """Reverses Higgs codebook delay pattern: [L, N] -> [L - (N - 1), N]."""
    l_len, n_cb = delayed_ln.shape
    t_len = l_len - (n_cb - 1)
    if t_len <= 0:
        raise ValueError(f"Delayed rows {l_len} < num_codebooks {n_cb}")
    out = torch.empty((t_len, n_cb), device=delayed_ln.device, dtype=delayed_ln.dtype)
    for c in range(n_cb):
        out[:, c] = delayed_ln[c : c + t_len, c]
    return out


def _sample_codebooks(logits_nv, temperature, top_p, top_k):
    """Samples one token per codebook from [N, V] logits."""
    if temperature <= 1e-5:
        return logits_nv.argmax(dim=-1)
    logits = logits_nv / temperature
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        kth = logits.topk(k, dim=-1).values[..., -1:]
        logits = torch.where(logits < kth, float("-inf"), logits)
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cum > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        scatter = torch.zeros_like(remove)
        scatter.scatter_(-1, sorted_idx, remove)
        logits = torch.where(scatter, float("-inf"), logits)
    return logits.softmax(dim=-1).multinomial(num_samples=1).squeeze(-1)


def _detect_degenerate_tail(cb0_history, min_const_run=60, max_period=8):
    """Detects true runaway loops (>=2.4s frozen/cyclic or >=3.4s low-entropy), ignoring speech pauses."""
    n = len(cb0_history)
    if n >= min_const_run:
        tail_val = cb0_history[-1]
        if tail_val not in (BOC_ID, EOC_ID) and all(t == tail_val for t in cb0_history[-min_const_run:]):
            run = min_const_run
            while run < n and cb0_history[-(run + 1)] == tail_val:
                run += 1
            return run
    for period in range(2, max_period + 1):
        repeats = max(6, (min_const_run + period - 1) // period)
        span = period * repeats
        if n < span:
            continue
        cycle = cb0_history[-period:]
        if any(t in (BOC_ID, EOC_ID) for t in cycle):
            continue
        if all(cb0_history[-span + i] == cycle[i % period] for i in range(span)):
            return span
    # Low-entropy drone: <= 5 unique tokens across 85 frames (3.4s).
    if n >= 85 and len(set(cb0_history[-85:])) <= 5:
        return 85
    return 0


def _generate_higgs_waveform(
    model,
    tokenizer,
    text,
    delayed_ref,
    ref_text,
    max_new_tokens,
    temperature=0.8,
    top_p=0.95,
    top_k=50,
    log_cb=print,
):
    """Runs single-pass KV-cached Higgs generation with degenerate-loop protection."""
    n_cb = model.num_codebooks
    prompt_ids = model._build_prompt_ids(
        tokenizer,
        text,
        num_ref_tokens=0 if delayed_ref is None else delayed_ref.shape[0],
        reference_text=ref_text,
    )
    inputs_embeds = model._prefill_embeds(prompt_ids, delayed_ref)
    out = model.model(inputs_embeds=inputs_embeds, use_cache=True)
    past = out.past_key_values
    hidden_last = out.last_hidden_state[:, -1, :]
    position = inputs_embeds.shape[1]

    delay_count = 0
    eoc_countdown = None
    eoc_step = 0
    rows = []
    cb0_history = []
    truncated = False

    for _ in range(max_new_tokens):
        logits_nv = model.audio_head(hidden_last).to(torch.float32)[0]

        if delay_count >= n_cb:
            # Never emit BOC mid-stream.
            logits_nv[:, BOC_ID] = float("-inf")
            if eoc_countdown is None:
                if n_cb > 1:
                    logits_nv[1:, EOC_ID] = float("-inf")
            else:
                # During EOC wind-down, active trailing codebooks must stay in codec vocab [0, 1024).
                active_start = min(n_cb, eoc_step + 1)
                if active_start < n_cb:
                    logits_nv[active_start:, EOC_ID] = float("-inf")

        if eoc_countdown is not None:
            # Speech is already finished (cb0 emitted EOC); decode remaining delay-tail
            # codebooks greedily so random sampling cannot inject a loud noise burst.
            codes_n = logits_nv.argmax(dim=-1).to(torch.long)
            codes_n[: min(n_cb, eoc_step + 1)] = EOC_ID
            eoc_step += 1
            eoc_countdown -= 1
            if eoc_countdown <= 0:
                break
        else:
            codes_n = _sample_codebooks(logits_nv, temperature, top_p, top_k).to(torch.long)
            if delay_count < n_cb:
                next_cb = delay_count + 1
                if next_cb < n_cb:
                    codes_n[next_cb:] = BOC_ID
                delay_count += 1
            elif int(codes_n[0].item()) == EOC_ID:
                if n_cb <= 2:
                    break
                eoc_countdown = n_cb - 2
                eoc_step = 1

        rows.append(codes_n.cpu())

        if delay_count >= n_cb and eoc_countdown is None:
            cb0_history.append(int(codes_n[0].item()))
            trim_len = _detect_degenerate_tail(cb0_history)
            if trim_len > 0:
                log_cb("[Higgs TTS 3] Stopped repetition loop early and trimmed degenerate tail.")
                keep_len = max(n_cb, len(rows) - trim_len)
                rows = rows[:keep_len]
                truncated = True
                break

        step_embed = model.audio_embedding(codes_n.unsqueeze(0)).unsqueeze(1)
        cache_pos = torch.tensor([position], device=model.device)
        out = model.model(
            inputs_embeds=step_embed.to(inputs_embeds.dtype),
            past_key_values=past,
            use_cache=True,
            cache_position=cache_pos,
        )
        past = out.past_key_values
        hidden_last = out.last_hidden_state[:, -1, :]
        position += 1

    if len(rows) < n_cb:
        return torch.zeros(0, dtype=torch.float32)
    delayed_ln = torch.stack(rows, dim=0)
    codes_tn = _reverse_delay_pattern(delayed_ln)
    if eoc_countdown is not None and not truncated and len(codes_tn) > 2:
        # Drop the single final EOC-boundary frame to avoid DAC boundary pops.
        codes_tn = codes_tn[:-1]
    audio = model._decode_codes(codes_tn)
    if audio.numel() > 0:
        fade = min(audio.numel(), max(1, int(0.015 * model.config.sample_rate)))
        audio[-fade:] *= torch.linspace(1.0, 0.0, fade, dtype=audio.dtype)
    return audio


def _prepare_reference(state, ref_voice_wav, output_path, log_cb=print):
    """Encodes and caches the reference voice codes in state."""
    if not ref_voice_wav:
        return None, None
    model = state["model"]
    ref_stat = os.stat(ref_voice_wav).st_mtime_ns
    transcript = Path(ref_voice_wav).with_suffix(".txt")
    has_transcript = transcript.is_file() and transcript.resolve().parent == transcript.parent.resolve()
    if not has_transcript:
        transcribed = get_or_create_reference_transcription(ref_voice_wav, log_cb=log_cb)
        has_transcript = bool(transcribed) and transcript.is_file()
    txt_stat = transcript.stat().st_mtime_ns if has_transcript else None
    ref_key = (ref_voice_wav, ref_stat, txt_stat)

    if state["ref_key"] != ref_key:
        prompt = output_path.with_suffix(".reference.wav")
        try:
            convert_dubbing_reference(ref_voice_wav, prompt)
            audio, sample_rate = sf.read(prompt, dtype="float32")
        finally:
            prompt.unlink(missing_ok=True)
        codes_tn = model._encode_reference(torch.from_numpy(audio), sample_rate)
        state["ref_codes"] = _apply_delay_pattern(codes_tn.cpu())
        state["ref_text"] = transcript.read_text(encoding="utf-8-sig").strip() if has_transcript else None
        state["ref_key"] = ref_key

    return state["ref_codes"], state["ref_text"]


def synthesize_higgs(state, text, ref_voice_wav, output_wav_path, log_cb=print):
    """Synthesizes speech with Higgs TTS 3 and optional zero-shot voice cloning."""
    model = state["model"]
    tokenizer = state["tokenizer"]
    output = Path(output_wav_path)
    clean_text = (text or "").strip()
    sr = model.config.sample_rate

    with torch.inference_mode():
        delayed_ref, ref_text = _prepare_reference(state, ref_voice_wav, output, log_cb=log_cb)
        max_new_tokens = min(1500, max(180, int(len(clean_text) * 4.0) + 100))
        audio = _generate_higgs_waveform(
            model, tokenizer, clean_text, delayed_ref, ref_text,
            max_new_tokens=max_new_tokens, temperature=0.8, top_p=0.95, top_k=50, log_cb=log_cb,
        )

    if not audio.numel():
        raise RuntimeError("Higgs returned no audio.")
    sf.write(output, audio.detach().cpu().float().numpy(), sr)
