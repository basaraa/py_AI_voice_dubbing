"""Offline Chatterbox synthesis with Japanese V3 and a Czech fine-tune."""

from pathlib import Path

from modules.audio_utils import convert_dubbing_reference, get_cached_tts_files
from modules.config import sf


CHATTERBOX_CHECKPOINTS = {
    "cs": "cs/Chatterbox-TTS-Czech/t3_cs.safetensors",
    "ja": "t3_mtl23ls_v3.safetensors",
}


def load_chatterbox_model(target_lang, log_cb=print):
    try:
        from modules.ai_runtime import DEVICE, torch
        import perth
        from safetensors.torch import load_file
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS, Conditionals
        from chatterbox.models.s3gen import S3Gen
        from chatterbox.models.t3 import T3
        from chatterbox.models.t3.modules.t3_config import T3Config
        from chatterbox.models.tokenizers import MTLTokenizer
        from chatterbox.models.voice_encoder import VoiceEncoder
        from chatterbox.models.t3.modules.cond_enc import T3Cond
    except ImportError as exc:
        raise RuntimeError(f"Chatterbox could not start. Check the startup package installation log. {exc}") from exc
    if not callable(perth.PerthImplicitWatermarker):
        raise RuntimeError("Chatterbox could not load the Perth watermarker. Check the startup package installation log.")

    checkpoint = CHATTERBOX_CHECKPOINTS[target_lang]
    filenames = ["ve.pt", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt"]
    if target_lang == "ja":
        filenames.append(checkpoint)
    assets = get_cached_tts_files("ResembleAI/chatterbox", filenames, log_cb)
    if target_lang == "cs":
        assets.update(get_cached_tts_files("niobures/Chatterbox-TTS", (checkpoint,), log_cb))
    log_cb(f"[Chatterbox] Loading {checkpoint} on {DEVICE.upper()}...")
    voice_encoder = VoiceEncoder()
    voice_encoder.load_state_dict(torch.load(assets["ve.pt"], map_location="cpu", weights_only=True))
    generator = S3Gen()
    generator.load_state_dict(torch.load(assets["s3gen.pt"], map_location="cpu", weights_only=True))
    t3 = T3(T3Config.multilingual())
    t3.load_state_dict(load_file(str(assets[checkpoint]), device="cpu"))
    conditionals = torch.load(assets["conds.pt"], map_location="cpu", weights_only=True)
    default_voice = Conditionals(T3Cond(**conditionals["t3"]), conditionals["gen"]).to(DEVICE)
    model = ChatterboxMultilingualTTS(
        t3.to(DEVICE).eval(), generator.to(DEVICE).eval(), voice_encoder.to(DEVICE).eval(),
        MTLTokenizer(str(assets["grapheme_mtl_merged_expanded_v1.json"])), DEVICE,
    )
    return {"model": model, "default_voice": default_voice, "reference": None}


def synthesize_chatterbox(state, text, ref_voice_wav, target_lang, output_wav_path):
    model = state["model"]
    from modules.ai_runtime import torch
    with torch.inference_mode():
        if not ref_voice_wav:
            model.conds = state["default_voice"]
            state["reference"] = None
            if model.conds is None:
                raise RuntimeError("Chatterbox needs a reference voice or the built-in voice file conds.pt.")
        elif ref_voice_wav != state["reference"]:
            prompt_wav = Path(output_wav_path).with_suffix(".reference.wav")
            try:
                convert_dubbing_reference(ref_voice_wav, prompt_wav)
                model.prepare_conditionals(str(prompt_wav))
                state["reference"] = ref_voice_wav
            finally:
                prompt_wav.unlink(missing_ok=True)

        # The Czech fine-tune uses the multilingual tokenizer without a language tag.
        audio = model.generate(text, language_id="ja" if target_lang == "ja" else None)
    sf.write(output_wav_path, audio.squeeze(0).detach().cpu().numpy(), model.sr)
