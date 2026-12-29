from bisect import bisect_left
from modules.config import *
from modules.audio_utils import (
    run_cmd, trim_audio_silence, estimate_pitch_f0, clear_vram,
    scan_voices_directory, extract_audio_from_video, separate_sources
)
from modules.dialogue_detection import dialogue_samples, identify, local_onnx, unit

# ==============================================================================
# 3. SPEAKER DIARIZATION & AUTOMATIC VOICE ASSIGNMENT
# ==============================================================================

class OfflineSpeakerEncoder:
    def __init__(self, log_cb=print):
        from modules.ai_runtime import DEVICE
        self.backend = None
        self.encoder = None
        try:
            import onnxruntime as ort
            model_path = local_onnx("onnx-community/wespeaker-voxceleb-resnet34-LM")
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if DEVICE == "cuda" else ["CPUExecutionProvider"]
            try:
                self.encoder = ort.InferenceSession(model_path, providers=providers)
            except Exception:
                self.encoder = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            self.backend = "wespeaker_onnx"
            log_cb("[Diarization] Loaded offline WeSpeaker ResNet34-LM (ONNX) model.")
        except Exception:
            try:
                from speechbrain.inference.speaker import EncoderClassifier
                log_cb("[Diarization] Loading offline SpeechBrain ECAPA-TDNN model...")
                from huggingface_hub import snapshot_download
                source = snapshot_download("speechbrain/spkrec-ecapa-voxceleb", local_files_only=True)
                self.encoder = EncoderClassifier.from_hparams(source=source, run_opts={"device": DEVICE})
                self.backend = "speechbrain"
            except Exception:
                try:
                    from resemblyzer import VoiceEncoder
                    log_cb("[Diarization] Loading offline Resemblyzer...")
                    self.encoder = VoiceEncoder(device=DEVICE)
                    self.backend = "resemblyzer"
                except Exception as e:
                    log_cb(f"[Warning] Neural speaker encoder unavailable: {e}")
                    self.backend = "fallback"

    def embed_utterance(self, wav_data, sr=SAMPLE_RATE):
        from modules.ai_runtime import DEVICE, torch
        if self.backend == "wespeaker_onnx":
            import torchaudio
            wav_16k = _resample_mono_16k(wav_data, sr)
            if len(wav_16k) < 400:
                wav_16k = np.pad(wav_16k, (0, 400 - len(wav_16k)), mode="constant")
            wav_tensor = torch.from_numpy(wav_16k).unsqueeze(0) * 32768.0
            fbank = torchaudio.compliance.kaldi.fbank(
                wav_tensor,
                num_mel_bins=80,
                frame_length=25,
                frame_shift=10,
                dither=0.0,
                sample_frequency=16000,
                window_type="hamming",
                use_energy=False,
            )
            fbank = fbank - fbank.mean(dim=0, keepdim=True)
            inp = fbank.unsqueeze(0).numpy().astype(np.float32)
            emb = self.encoder.run(["last_hidden_state"], {"input_features": inp})[0].squeeze(0)
            return emb / (np.linalg.norm(emb) + 1e-8)
        elif self.backend == "speechbrain":
            if sr != 16000:
                import math
                import scipy.signal
                g = math.gcd(16000, int(sr))
                up = 16000 // g
                down = int(sr) // g
                wav_data = scipy.signal.resample_poly(wav_data, up, down)
            tensor = torch.tensor(wav_data, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                emb = self.encoder.encode_batch(tensor).squeeze().cpu().numpy()
            del tensor
            return emb / (np.linalg.norm(emb) + 1e-8)
        elif self.backend == "resemblyzer":
            from resemblyzer import preprocess_wav
            wav_pre = preprocess_wav(wav_data, source_sr=sr)
            emb = self.encoder.embed_utterance(wav_pre)
            return emb / (np.linalg.norm(emb) + 1e-8)
        else:
            return np.zeros(192, dtype=np.float32)

def _safe_profile_path(filename):
    """Resolves a filename strictly inside SPEAKER_PROFILES_DIR (path traversal guard)."""
    base_dir = os.path.realpath(SPEAKER_PROFILES_DIR)
    target = os.path.realpath(os.path.join(base_dir, os.path.basename(filename)))
    if os.path.dirname(target) != base_dir:
        raise ValueError(f"Unsafe profile path: {filename}")
    return target

def _infer_voice_from_filename(name):
    """Infers a default Supertonic voice label from a filename suffix like '_M4' or '_F2'."""
    m = re.search(r'(?:^|[_\-\s])([MF][1-5])(?:$|[_\-\s])', name, re.IGNORECASE)
    if m:
        vid = m.group(1).upper()
        return f"⚡ Supertonic [{vid}]"
    return "⚡ Supertonic [M1]"

def load_speaker_profiles_meta():
    """Loads speaker_profiles/profiles.json and auto-discovers any new audio files in speaker_profiles/."""
    try:
        os.makedirs(SPEAKER_PROFILES_DIR, exist_ok=True)
    except PermissionError:
        if not os.path.isdir(SPEAKER_PROFILES_DIR):
            return {}
    meta = {}
    if os.path.exists(PROFILES_META_FILE):
        try:
            with open(PROFILES_META_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    meta = loaded
        except Exception:
            meta = {}

    valid_exts = ('.wav', '.mp3', '.flac', '.ogg', '.m4a')
    found_files = {}
    for fname in sorted(os.listdir(SPEAKER_PROFILES_DIR)):
        if fname.lower().endswith(valid_exts):
            pname = os.path.splitext(fname)[0]
            found_files[pname] = fname

    changed = False
    for pname, fname in found_files.items():
        if pname not in meta:
            meta[pname] = {
                "file": fname,
                "voice": _infer_voice_from_filename(pname),
                "enabled": True
            }
            changed = True
        elif not meta[pname].get("file"):
            meta[pname]["file"] = fname
            changed = True

    # Remove entries whose audio file no longer exists on disk
    missing = [k for k, v in meta.items() if k not in found_files and not os.path.exists(_safe_profile_path(v.get("file", f"{k}.wav")))]
    for k in missing:
        del meta[k]
        changed = True

    if changed:
        save_speaker_profiles_meta(meta)
    return meta

def save_speaker_profiles_meta(meta):
    """Persists speaker_profiles/profiles.json."""
    os.makedirs(SPEAKER_PROFILES_DIR, exist_ok=True)
    with open(PROFILES_META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

def _read_audio_mono_float(audio_path):
    """Reads wav/mp3/m4a/flac into mono float32 array and sample rate."""
    try:
        data, sr = sf.read(audio_path)
    except Exception:
        tmp_wav = _safe_profile_path("_tmp_decode.wav")
        run_cmd(["ffmpeg", "-y", "-i", audio_path, "-ac", "1", "-ar", "16000", tmp_wav])
        data, sr = sf.read(tmp_wav)
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)
    if len(data.shape) > 1:
        data = np.mean(data, axis=1)
    return data.astype(np.float32), int(sr)

def get_or_compute_profile_embedding(profile_name, wav_path, encoder=None, log_cb=print):
    """Loads cached .npy speaker embedding or computes it in 10s chunks using OfflineSpeakerEncoder."""
    backend_tag = getattr(encoder, "backend", None) or "default"
    npy_path = _safe_profile_path(f"{profile_name}.{backend_tag}.npy")
    if os.path.exists(npy_path) and os.path.exists(wav_path):
        try:
            if os.path.getmtime(npy_path) >= os.path.getmtime(wav_path):
                emb = np.load(npy_path, allow_pickle=False).ravel()
                norm = np.linalg.norm(emb)
                if np.isfinite(norm) and norm > 1e-8:
                    return (emb / norm).astype(np.float32)
        except Exception:
            pass

    if encoder is None:
        return None

    data, sr = _read_audio_mono_float(wav_path)
    data = trim_audio_silence(data, sr, db_thresh=26)
    if len(data) < int(sr * 0.5):
        return None

    chunk_len = int(sr * 10.0)
    embs = []
    for start in range(0, len(data), chunk_len):
        chunk = data[start:start + chunk_len]
        if len(chunk) < int(sr * 0.5) and len(embs) > 0:
            continue
        emb = np.asarray(encoder.embed_utterance(chunk, sr=sr)).ravel()
        if np.isfinite(emb).all() and np.linalg.norm(emb) > 1e-8:
            embs.append(unit(emb))

    if not embs:
        return None
    avg_emb = np.mean(np.stack(embs, axis=0), axis=0)
    avg_emb = (avg_emb / (np.linalg.norm(avg_emb) + 1e-8)).astype(np.float32)
    try:
        np.save(npy_path, avg_emb)
    except Exception as e:
        log_cb(f"[Profiles] Could not cache embedding for '{profile_name}': {e}")
    return avg_emb

def load_active_speaker_profiles(encoder, log_cb=print, profile_names=None):
    """Returns list of active profile dicts: [{'name', 'voice', 'embedding'}]."""
    meta = load_speaker_profiles_meta()
    active = []
    for pname, info in sorted(meta.items()):
        if profile_names is not None and pname not in profile_names:
            continue
        if not info.get("enabled", True):
            continue
        fname = info.get("file", f"{pname}.wav")
        try:
            fpath = _safe_profile_path(fname)
        except ValueError:
            continue
        if not os.path.exists(fpath):
            continue
        try:
            emb = get_or_compute_profile_embedding(pname, fpath, encoder=encoder, log_cb=log_cb)
        except Exception as exc:
            log_cb(f"[Profiles] Cannot encode '{pname}' ({exc}). Skipping this profile.")
            continue
        if emb is not None:
            active.append({
                "name": pname,
                "voice": info.get("voice", "⚡ Supertonic [M1]"),
                "embedding": emb
            })
    requested = len(profile_names) if profile_names is not None else sum(
        bool(info.get("enabled", True)) for info in meta.values())
    log_cb(f"[Profiles] Loaded {len(active)} of {requested} requested profiles.")
    return active

def _extract_short_voice_tag(voice_str):
    """Extracts a clean short tag like 'M4' or 'AntoninNeural' from a UI voice string."""
    s = (voice_str or "").strip()
    m = re.search(r'\b([MF][1-5])\b', s)
    if m:
        return m.group(1)
    m_edge = re.search(r'([a-z]{2}-[A-Z]{2}-(\w+?)Neural)', s)
    if m_edge:
        return m_edge.group(2)
    cleaned = re.sub(r'[^A-Za-z0-9]+', '_', s).strip('_')
    return cleaned[:20] if cleaned else "M1"

def create_speaker_profile_from_segments(video_path, selected_segments, target_voice_str, speech_audio_path=None, use_separation=True, log_cb=print):
    """
    Extracts clean speech from selected subtitle segments, concatenates up to 40s,
    saves <video>_<voice>.wav + .npy into speaker_profiles/, and registers it in profiles.json.
    """
    if not selected_segments:
        raise ValueError("No subtitle lines selected.")

    vid_base = re.sub(r'[^A-Za-z0-9_\-]+', '_', os.path.splitext(os.path.basename(video_path or "video"))[0]).strip("_") or "video"
    vid_base = vid_base[:40]
    voice_tag = _extract_short_voice_tag(target_voice_str)
    base_name = f"{vid_base}_{voice_tag}"

    meta = load_speaker_profiles_meta()
    profile_name = base_name
    suffix = 2
    while profile_name in meta or os.path.exists(_safe_profile_path(f"{profile_name}.wav")):
        profile_name = f"{base_name}_{suffix}"
        suffix += 1

    temp_files = []
    try:
        # If no pre-extracted audio exists yet, extract only the needed span via ffmpeg
        if not speech_audio_path or not os.path.exists(speech_audio_path):
            if not video_path or not os.path.exists(video_path):
                raise ValueError("No audio or video source available to extract voice sample.")
            tmp_raw = _safe_profile_path(f"_tmp_raw_{profile_name}.wav")
            temp_files.append(tmp_raw)
            log_cb("[Profiles] Extracting audio from video for voice profile...")
            extract_audio_from_video(video_path, tmp_raw)
            if use_separation:
                tmp_sep_dir = _safe_profile_path(f"_tmp_sep_{profile_name}")
                os.makedirs(tmp_sep_dir, exist_ok=True)
                vocals_p, _ = separate_sources(tmp_raw, tmp_sep_dir, log_cb=log_cb)
                speech_audio_path = vocals_p
            else:
                speech_audio_path = tmp_raw

        audio_data, sr = _read_audio_mono_float(speech_audio_path)
        chunks = []
        gap = np.zeros(int(sr * 0.12), dtype=np.float32)
        total_samples = 0
        max_samples = int(sr * 40.0)

        for seg in sorted(selected_segments, key=lambda x: float(x.get("start", 0))):
            s_idx = max(0, int(float(seg["start"]) * sr))
            e_idx = min(len(audio_data), int(float(seg["end"]) * sr))
            if e_idx <= s_idx:
                continue
            chunk = trim_audio_silence(audio_data[s_idx:e_idx], sr, db_thresh=26)
            if len(chunk) < int(sr * 0.20):
                continue
            if total_samples + len(chunk) > max_samples:
                remaining = max_samples - total_samples
                if remaining > int(sr * 0.5):
                    chunks.append(chunk[:remaining])
                    total_samples += remaining
                break
            chunks.append(chunk)
            chunks.append(gap)
            total_samples += len(chunk) + len(gap)

        if total_samples < int(sr * 1.5):
            raise ValueError("Selected lines contain less than 1.5s of clean speech. Please select more lines.")

        combined = np.concatenate(chunks).astype(np.float32)
        peak = float(np.max(np.abs(combined)))
        if peak > 1e-5:
            combined = combined * (0.90 / peak)

        out_wav = _safe_profile_path(f"{profile_name}.wav")
        sf.write(out_wav, combined, sr)

        encoder = OfflineSpeakerEncoder(log_cb=log_cb)
        emb = get_or_compute_profile_embedding(profile_name, out_wav, encoder=encoder, log_cb=log_cb)
        del encoder
        clear_vram()

        if emb is None:
            raise ValueError("Failed to compute speaker embedding for the selected audio.")

        meta[profile_name] = {
            "file": f"{profile_name}.wav",
            "voice": target_voice_str,
            "enabled": True
        }
        save_speaker_profiles_meta(meta)
        dur_sec = len(combined) / float(sr)
        log_cb(f"[Profiles] Created '{profile_name}' ({dur_sec:.1f}s) -> {target_voice_str}")
        return profile_name, dur_sec
    finally:
        for tf in temp_files:
            if os.path.exists(tf):
                try:
                    os.remove(tf)
                except Exception:
                    pass
        tmp_sep_dir = _safe_profile_path(f"_tmp_sep_{profile_name}")
        if os.path.isdir(tmp_sep_dir):
            shutil.rmtree(tmp_sep_dir, ignore_errors=True)

def load_silero_vad_model(log_cb=print):
    """Loads CPU-based Silero VAD (ONNX preferred) for speech boundary filtering."""
    try:
        from silero_vad import load_silero_vad
        try:
            model = load_silero_vad(onnx=True)
            log_cb("[Diarization] Loaded Silero VAD (ONNX CPU).")
            return model
        except Exception:
            model = load_silero_vad(onnx=False)
            log_cb("[Diarization] Loaded Silero VAD (PyTorch CPU).")
            return model
    except Exception as e:
        log_cb(f"[Diarization] Silero VAD unavailable ({e}); using energy trim fallback.")
        return None


def _resample_mono_16k(audio_chunk, sr):
    """Converts audio_chunk to 16000 Hz mono float32."""
    wav = np.asarray(audio_chunk, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1).astype(np.float32)
    if int(sr) != 16000 and len(wav) > 0:
        import scipy.signal
        g = math.gcd(16000, int(sr))
        wav = scipy.signal.resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
    return wav


def extract_speech_with_vad(audio_chunk, sr, vad_model=None, threshold=0.45):
    """
    Extracts spoken regions from a subtitle audio slice using Silero VAD.
    Returns (speech_16k, 16000, speech_ratio).
    """
    wav_16k = _resample_mono_16k(audio_chunk, sr)
    if len(wav_16k) == 0:
        return wav_16k, 16000, 0.0

    if vad_model is None or len(wav_16k) < int(16000 * 0.25):
        trimmed = trim_audio_silence(wav_16k, 16000)
        return trimmed, 16000, 0.5

    try:
        from modules.ai_runtime import torch
        from silero_vad import get_speech_timestamps
        timestamps = get_speech_timestamps(
            torch.from_numpy(wav_16k),
            vad_model,
            sampling_rate=16000,
            threshold=threshold,
            min_speech_duration_ms=120,
            min_silence_duration_ms=100,
            speech_pad_ms=40,
        )
        if timestamps:
            if len(timestamps) > 1:
                durations = [int(ts["end"]) - int(ts["start"]) for ts in timestamps]
                max_dur = max(durations)
                edge_pad = int(16000 * 0.10)
                min_edge_blip = int(16000 * 0.25)
                kept = [
                    ts for ts, dur in zip(timestamps, durations)
                    if not (
                        dur < min_edge_blip
                        and dur < 0.35 * max_dur
                        and (int(ts["start"]) <= edge_pad or int(ts["end"]) >= len(wav_16k) - edge_pad)
                    )
                ]
                if kept:
                    timestamps = kept
            parts = [wav_16k[int(ts["start"]):int(ts["end"])] for ts in timestamps if int(ts["end"]) > int(ts["start"])]
            if parts:
                speech_16k = np.concatenate(parts).astype(np.float32)
                speech_ratio = float(len(speech_16k)) / float(max(1, len(wav_16k)))
                if len(speech_16k) >= int(16000 * 0.15):
                    return speech_16k, 16000, speech_ratio
        return wav_16k[:0], 16000, 0.0
    except Exception:
        return wav_16k[:0], 16000, 0.0


def classify_segments_gender_neural_batched(chunks_16k, log_cb=print, batch_size=16):
    """
    Classifies gender for a list of 16kHz mono chunks in batches before clustering.
    Uses fp16 on CUDA for speed/low VRAM (with fp32 fallback) and immediately unloads.
    Returns list of (gender_label, female_prob) aligned with chunks_16k.
    """
    if not chunks_16k:
        return []

    results = [(None, 0.5)] * len(chunks_16k)
    model_id = "prithivMLmods/Common-Voice-Gender-Detection"
    feature_extractor = None
    model = None
    try:
        from modules.ai_runtime import DEVICE, torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        log_cb(f"[Gender] Running batched neural gender pre-classification on {len(chunks_16k)} segments...")
        feature_extractor = AutoFeatureExtractor.from_pretrained(model_id, trust_remote_code=False, local_files_only=True)
        model = AutoModelForAudioClassification.from_pretrained(model_id, trust_remote_code=False, local_files_only=True)

        use_fp16 = ("cuda" in str(DEVICE).lower())
        if use_fp16:
            try:
                model = model.half().to(DEVICE)
            except Exception:
                use_fp16 = False
                model = model.to(DEVICE)
        else:
            model = model.to(DEVICE)
        model.eval()

        id2label = getattr(model.config, "id2label", {}) or {}
        male_idx = None
        female_idx = None
        for k, v in id2label.items():
            lbl = str(v).strip().lower()
            if "female" in lbl or lbl in ("f", "woman"):
                female_idx = int(k)
            elif "male" in lbl or lbl in ("m", "man"):
                male_idx = int(k)

        if male_idx is None or female_idx is None:
            log_cb(f"[Gender] Unexpected model labels {id2label}; falling back to F0.")
            return results

        max_samples = int(16000 * 6.0)
        for start in range(0, len(chunks_16k), max(1, int(batch_size))):
            batch_clips = [np.asarray(c[:max_samples], dtype=np.float32) for c in chunks_16k[start:start + batch_size]]
            inputs = feature_extractor(batch_clips, sampling_rate=16000, return_tensors="pt", padding=True)
            if use_fp16:
                inputs = {
                    k: (v.to(DEVICE, dtype=torch.float16) if v.is_floating_point() else v.to(DEVICE))
                    for k, v in inputs.items()
                }
            else:
                inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            try:
                with torch.no_grad():
                    logits = model(**inputs).logits
                    probs = torch.nn.functional.softmax(logits.float(), dim=-1).detach().cpu().numpy()
            except Exception:
                if use_fp16:
                    use_fp16 = False
                    model = model.float().to(DEVICE)
                    inputs = {
                        k: (v.float() if v.is_floating_point() else v)
                        for k, v in inputs.items()
                    }
                    with torch.no_grad():
                        logits = model(**inputs).logits
                        probs = torch.nn.functional.softmax(logits.float(), dim=-1).detach().cpu().numpy()
                else:
                    raise
            del inputs, logits

            for offset, row in enumerate(probs):
                p_f = float(row[female_idx])
                p_m = float(row[male_idx])
                denom = p_f + p_m
                female_prob = (p_f / denom) if denom > 1e-8 else 0.5
                g_lbl = "female" if female_prob >= 0.5 else "male"
                results[start + offset] = (g_lbl, float(female_prob))
        return results
    except Exception as e:
        log_cb(f"[Gender] Batched neural gender pre-classification skipped ({e}); using fallback.")
        return results
    finally:
        if model is not None:
            del model
        if feature_extractor is not None:
            del feature_extractor
        clear_vram()


def assign_supertonic_voices_to_speakers(speakers, profile="asia"):
    """
    Assigns Supertonic voices (M1-M5 / F1-F5) strictly according to character gender and speaking duration:
      - Uses neural gender classification when available and confident (>= 0.60)
      - Otherwise falls back to F0 cutoffs:
          * Asia (China, Japan, Korea): Male < 165.0 Hz, Female >= 165.0 Hz
          * Western / Europe (US, EU): Male < 155.0 Hz, Female >= 155.0 Hz
      - Definitive spk_info["gender"] = "male" | "female" is stored for all UI views.
      - Male with longest speaking duration gets M1, second M2, etc.
      - Female with longest speaking duration gets F1, second F2, etc.
      - Skips speakers locked to a Known Voice Profile (is_profile=True).
    """
    if not speakers:
        return

    is_asia = "azia" in str(profile).lower() or "ázij" in str(profile).lower() or "asia" in str(profile).lower()
    split_threshold = 165.0 if is_asia else 155.0

    male_speakers = []
    female_speakers = []

    for spk_id, spk_info in speakers.items():
        f0 = spk_info.get("avg_f0", 140.0)
        dur = sum(s.get("speech_seconds", 0.) for s in spk_info.get("segments", [])
                  if s.get("voice_reference")) or spk_info.get("total_duration", 0.0)
        neural_gender = spk_info.get("neural_gender")
        neural_prob = float(spk_info.get("neural_gender_prob", 0.0) or 0.0)

        if neural_gender in ("male", "female") and neural_prob >= 0.60:
            is_fem = (neural_gender == "female")
            spk_info["gender_confidence"] = f"{neural_gender} (Neural={neural_prob * 100:.0f}%, F0={f0:.0f}Hz)"
        else:
            is_fem = (f0 >= split_threshold)
            spk_info["gender_confidence"] = f"{'female' if is_fem else 'male'} (F0={f0:.1f}Hz, thresh={split_threshold:.0f}Hz)"

        spk_info["gender"] = "female" if is_fem else "male"
        spk_info["is_female"] = is_fem

        if spk_info.get("is_profile"):
            continue

        if is_fem:
            female_speakers.append((spk_id, spk_info, dur))
        else:
            male_speakers.append((spk_id, spk_info, dur))

    # Sort each gender independently by total speaking duration (longest speaking first!)
    male_speakers.sort(key=lambda x: x[2], reverse=True)
    female_speakers.sort(key=lambda x: x[2], reverse=True)

    # Use unclaimed voices before reusing one already assigned to a profile.
    reserved = {info.get("supertonic_voice") for info in speakers.values() if info.get("is_profile")}
    for group, catalog in ((male_speakers, SUPERTONIC_MALE_RANKED),
                           (female_speakers, SUPERTONIC_FEMALE_RANKED)):
        choices = sorted(catalog, key=lambda voice: voice in reserved)
        for rank, (_, info, _) in enumerate(group):
            chosen = choices[rank % len(choices)]
            info["supertonic_voice"] = chosen
            info["assigned_voice"] = f"⚡ Supertonic [{chosen}]"
            for seg in info.get("segments", []):
                if not seg.get("voice_override"):
                    seg["assigned_voice"] = info["assigned_voice"]


def diarize_segments_direct(audio_path, segments, max_speakers=6, log_cb=print, profile="asia",
                            similarity_threshold=0.50, active_profiles=None, profile_names=None):
    """Identify characters from solo dialogue, keeping original subtitle times and text."""
    limit = None if max_speakers is None else max(1, int(max_speakers))
    mode = "dynamic character count" if limit is None else f"up to {limit} automatic voices"
    log_cb(f"[Diarization] Analyzing subtitle dialogue with {mode}.")
    for seg in segments:
        seg.update(speaker=None, f0=140.0, seg_gender=None, seg_female_prob=.5,
                   voice_reference=False, speech_ratio=0., speech_seconds=0.,
                   verified_words=0, word_confidence=0., speaker_uncertain=False,
                   detected_identity=None)
        seg.pop("assigned_voice", None)
        seg.pop("shared_voice", None)
        seg.pop("voice_override", None)
    if not segments:
        return segments, {}

    vad = load_silero_vad_model(log_cb=log_cb)
    samples = dialogue_samples(audio_path, segments, vad, extract_speech_with_vad,
                               _resample_mono_16k, log_cb)
    del vad
    genders = classify_segments_gender_neural_batched(
        [s["clip"] for s in samples], log_cb=log_cb, batch_size=4)
    usable = []
    if samples:
        encoder = OfflineSpeakerEncoder(log_cb=log_cb)
        use_spectrum = encoder.backend == "resemblyzer"
        if use_spectrum:
            from modules.speaker_identification import center_resemblyzer, spectral_envelope
        if encoder.backend == "fallback":
            raise RuntimeError("Character detection requires a local speaker encoder. No encoder is available.")
        if active_profiles is None:
            active_profiles = load_active_speaker_profiles(encoder, log_cb=log_cb, profile_names=profile_names)
        elif active_profiles is not None and profile_names is not None:
            active_profiles = [p for p in active_profiles if p["name"] in profile_names]
        failures = 0
        for sample, (gender, probability) in zip(samples, genders):
            clip = sample.pop("clip")
            line = segments[sample["index"]]
            pitch = float(estimate_pitch_f0(clip, sr=16000))
            line.update(f0=pitch, seg_gender=gender, seg_female_prob=float(probability))
            try:
                vector = np.asarray(encoder.embed_utterance(clip, sr=16000)).ravel()
                if not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-8:
                    raise ValueError("Invalid speaker embedding")
            except Exception as exc:
                failures += 1
                if failures == 1:
                    log_cb(f"[Diarization] Cannot encode dialogue ({exc}).")
                continue
            sample.update(vector=unit(vector), female=float(probability), pitch=pitch)
            if use_spectrum:
                sample["spectrum"] = spectral_envelope(clip)
            usable.append(sample)
        if failures:
            log_cb(f"[Diarization] Failed to encode {failures} dialogue samples.")
        if use_spectrum:
            usable, active_profiles = center_resemblyzer(usable, active_profiles or [])
        del encoder
        clear_vram()
        if not usable:
            raise RuntimeError("No dialogue could be encoded for character detection.")
    matched_profile_map = identify(usable, segments, limit, active_profiles or [],
                                   similarity_threshold, log_cb)

    # Fixed mode retains its nearest-character fallback for unvoiced cues.
    known = sorted((float(s["start"]), i) for i, s in enumerate(segments)
                   if limit is not None and s["speaker"] and s["speaker"] not in matched_profile_map)
    fallback = "Speaker_01"
    if limit is not None and not known:
        reserved = {p["name"].casefold() for p in active_profiles or []}
        number = 1
        while fallback.casefold() in reserved:
            number += 1
            fallback = f"Speaker_{number:02d}"
    for seg in segments:
        if seg["speaker"] is None:
            pos = bisect_left(known, (float(seg["start"]), -1))
            nearby = known[max(0, pos-1):pos+1]
            if nearby:
                _, index = min(nearby, key=lambda x: abs(x[0] - float(seg["start"])))
                seg["speaker"] = segments[index]["speaker"]
            else:
                seg["speaker"] = fallback
            seg["speaker_uncertain"] = True

    uncertain = sum(s["speaker_uncertain"] for s in segments)
    log_cb(f"[Dialogue] {uncertain} of {len(segments)} lines marked for review in the subtitle table.")

    speakers = build_speakers_dict(segments)
    voices_dict = scan_voices_directory()
    for pname, prof in matched_profile_map.items():
        if pname in speakers:
            spk_info = speakers[pname]
            v_str = prof["voice"]
            spk_info["is_profile"] = True
            spk_info["assigned_voice"] = v_str
            spk_info["mode"] = "Voice Profile"
            m_st = re.search(r'\b([MF][1-5])\b', v_str)
            if m_st:
                spk_info["supertonic_voice"] = m_st.group(1)
            clone_label = re.search(r"\[(?:clone|klon)\]\s*(.+)", v_str, re.IGNORECASE)
            if clone_label:
                for vname, vpath in voices_dict.items():
                    if vname.casefold() == clone_label.group(1).strip().casefold():
                        spk_info["custom_voice_path"] = vpath
                        break
            for seg in spk_info.get("segments", []):
                seg["assigned_voice"] = v_str

    for info in speakers.values():
        refs = [s for s in info["segments"] if s["voice_reference"] and s["seg_gender"]]
        if refs:
            # Combine independent clean turns. Limit the influence of a single long line.
            values = [s["seg_female_prob"] for s in refs]
            weights = [min(3., s["speech_seconds"]) for s in refs]
            probability = float(.7 * np.median(values) + .3 * np.average(values, weights=weights))
            info["neural_gender"] = "female" if probability >= .5 else "male"
            info["neural_gender_prob"] = max(probability, 1. - probability)

    assign_supertonic_voices_to_speakers(speakers, profile=profile)

    for spk_id, info in sorted(speakers.items(), key=lambda x: x[1]["total_duration"], reverse=True):
        f0_val = info.get("avg_f0", 140.0)
        gender_str = "Female" if info.get("is_female") else "Male"
        conf = info.get("gender_confidence", "")
        tag = f"Profile ({info.get('assigned_voice')})" if info.get("is_profile") else f"Supertonic: {info.get('supertonic_voice')}"
        log_cb(f"[Character] {spk_id}: {gender_str} ({conf}) | F0={f0_val:.0f}Hz | Duration: {info['total_duration']:.1f}s | {tag}")

    return segments, speakers
    
def build_speakers_dict(segments, existing_speakers=None):
    """
    Constructs a dictionary of character metadata, calculating total speaking duration
    and robust median F0 pitch across all segment utterances.
    """
    existing = existing_speakers or {}
    speakers = {}

    for seg in segments:
        spk = seg["speaker"]
        if not spk:
            continue

        if spk not in speakers:
            old_data = existing.get(spk, {})
            speakers[spk] = {
                "segments": [],
                "total_duration": 0.0,
                "preview_file": old_data.get("preview_file", ""),
                "voice_path": old_data.get("voice_path", ""),
                "supertonic_voice": old_data.get("supertonic_voice", ""),
                "custom_voice_path": old_data.get("custom_voice_path", ""),
                "assigned_voice": old_data.get("assigned_voice", ""),
                "is_profile": old_data.get("is_profile", False),
                "mode": old_data.get("mode", "Auto"),
                "status": old_data.get("status", "Ready"),
                "avg_f0": old_data.get("avg_f0", 140.0)
            }
        dur = seg["end"] - seg["start"]
        speakers[spk]["segments"].append(seg)
        speakers[spk]["total_duration"] += dur

    for spk_id, spk_info in speakers.items():
        pitches = [s["f0"] for s in spk_info["segments"]
                   if s.get("voice_reference", True) and 65. < s.get("f0", 0.) < 350.]
        if len(pitches) >= 2:
            arr = np.array(pitches, dtype=np.float32)
            # Robustný medián cez percentil 20-80 (odfiltruje outliere z tónových jazykov)
            p20, p80 = np.percentile(arr, 20), np.percentile(arr, 80)
            robust = arr[(arr >= p20) & (arr <= p80)]
            median_f0 = float(np.median(robust if len(robust) > 0 else arr))
            std_f0 = float(np.std(robust if len(robust) > 0 else arr))
            spk_info["avg_f0"] = median_f0
            spk_info["f0_std"] = std_f0
        elif pitches:
            spk_info["avg_f0"] = float(pitches[0])
            spk_info["f0_std"] = 0.0
        else:
            spk_info["avg_f0"] = 140.0
            spk_info["f0_std"] = 0.0

    return speakers

def generate_speaker_previews(audio_path, speakers, output_dir):
    """Read only the short candidate ranges, never the entire film."""
    from pathlib import Path

    if not speakers:
        return
    folder = Path(output_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(audio_path) as source:
        sr = source.samplerate

        def read_clip(seg):
            start = min(len(source), max(0, int(seg["start"] * sr)))
            stop = min(len(source), int(seg["end"] * sr), start + 8 * sr)
            if stop <= start:
                return np.empty(0, dtype=np.float32)
            source.seek(start)
            audio = source.read(stop - start, dtype="float32", always_2d=True)
            return trim_audio_silence(audio.mean(axis=1), sr)

        for spk_id, info in speakers.items():
            references = [s for s in info["segments"] if s.get("voice_reference")]
            candidates = references or [s for s in info["segments"] if not s.get("shared_voice")]
            ordered = sorted(candidates, key=lambda s: s["end"] - s["start"], reverse=True)
            best = None
            for seg in ordered:
                if 2.0 <= seg["end"] - seg["start"] <= 8.0:
                    clip = read_clip(seg)
                    if len(clip) >= int(sr * 2.5):
                        best = clip[:7 * sr]
                        break
            if best is None and ordered:
                best = read_clip(ordered[0])
            if best is None or not len(best):
                best = np.zeros(3 * sr, dtype=np.float32)

            output = (folder / f"{spk_id}_clean_voice.wav").resolve()
            if output.parent != folder:
                raise ValueError("Invalid speaker preview path")
            sf.write(str(output), best, sr)
            info["preview_file"] = str(output)
            if not info.get("voice_path"):
                info["voice_path"] = str(output)


def get_valid_voice_path(spk_id, state):
    speakers = state["data"].get("speakers", {})
    spk_data = speakers.get(spk_id, {})
    vp = spk_data.get("custom_voice_path") or spk_data.get("voice_path", "")
    if vp and os.path.exists(vp) and os.path.getsize(vp) > 1000:
        return vp
    pf = spk_data.get("preview_file", "")
    if pf and os.path.exists(pf) and os.path.getsize(pf) > 1000:
        return pf
    return None

def get_effective_voice_for_sub(sub, speakers_dict=None):
    """Returns the resolved voice label for a subtitle line."""
    v = sub.get("assigned_voice")
    if v and str(v).strip():
        return str(v).strip()
    if speakers_dict:
        spk = sub.get("speaker", "Speaker_01")
        spk_data = speakers_dict.get(spk, {})
        if spk_data.get("custom_voice_path"):
            return f"🧬 [Klon] {os.path.basename(spk_data['custom_voice_path'])}"
        elif spk_data.get("supertonic_voice"):
            return f"⚡ Supertonic [{spk_data['supertonic_voice']}]"
    return "⚡ Supertonic [M1]"


def _rebuild_speaker_segments(subtitles, speakers):
    """Rebuild segments lists and total_duration on remaining speakers without losing metadata."""
    for spk_info in speakers.values():
        spk_info["segments"] = []
        spk_info["total_duration"] = 0.0

    for sub in subtitles:
        spk_id = sub.get("speaker")
        if spk_id in speakers:
            speakers[spk_id]["segments"].append(sub)
            speakers[spk_id]["total_duration"] += max(0.0, float(sub.get("end", 0.0)) - float(sub.get("start", 0.0)))


def _resolve_speaker_default_voice(spk_info):
    """Return the canonical voice label stored for a speaker entry."""
    if spk_info.get("assigned_voice"):
        return spk_info["assigned_voice"]
    if spk_info.get("custom_voice_path"):
        return f"🧬 [Klon] {os.path.basename(spk_info['custom_voice_path'])}"
    if spk_info.get("supertonic_voice"):
        return f"⚡ Supertonic [{spk_info['supertonic_voice']}]"
    return "⚡ Supertonic [M1]"


def absorb_speakers_into_previous(subtitles, speakers, selected_speakers):
    """
    Reassigns every subtitle line belonging to selected_speakers to the nearest preceding
    non-selected speaker/voice in chronological order (falling back to the nearest following
    non-selected speaker for leading lines at the start of the timeline).

    Updates subtitles and speakers in-place and returns (reassigned_count, fallback_next_count, target_counts).
    """
    selected = set(selected_speakers or ())
    if not selected:
        raise ValueError("No character selected.")

    order = sorted(
        range(len(subtitles)),
        key=lambda i: (float(subtitles[i].get("start", 0.0)), int(subtitles[i].get("id", i))),
    )
    first_other = next((subtitles[i] for i in order if subtitles[i].get("speaker") not in selected), None)
    if first_other is None:
        raise ValueError("At least one other character must remain to receive the lines.")

    reassigned = 0
    fallback_next = 0
    target_counts = {}
    last_donor = None

    for idx in order:
        sub = subtitles[idx]
        if sub.get("speaker") not in selected:
            last_donor = sub
            continue

        donor = last_donor if last_donor is not None else first_other
        if last_donor is None:
            fallback_next += 1

        target_spk = donor["speaker"]
        target_voice = donor.get("assigned_voice") or get_effective_voice_for_sub(donor, speakers)
        sub["speaker"] = target_spk
        sub["assigned_voice"] = target_voice
        sub["speaker_uncertain"] = False
        if donor.get("voice_override"):
            sub["voice_override"] = True
        else:
            sub.pop("voice_override", None)
        if "detected_identity" in donor:
            sub["detected_identity"] = donor["detected_identity"]

        reassigned += 1
        target_counts[target_spk] = target_counts.get(target_spk, 0) + 1

    for spk_id in list(selected):
        speakers.pop(spk_id, None)

    _rebuild_speaker_segments(subtitles, speakers)
    return reassigned, fallback_next, target_counts


def assign_subtitles_to_speaker(subtitles, speakers, subtitle_ids, target_speaker):
    """
    Assigns the specified subtitle lines to an existing speaker, syncing their voice label,
    clearing stale per-line voice overrides and uncertainty flags, and rebuilding speaker stats.
    """
    if target_speaker not in speakers:
        raise ValueError(f"Character '{target_speaker}' does not exist.")
    id_set = {str(sid) for sid in (subtitle_ids or ())}
    if not id_set:
        raise ValueError("No subtitle lines selected.")

    target_voice = _resolve_speaker_default_voice(speakers[target_speaker])
    target_identity = next(
        (s.get("detected_identity") for s in subtitles
         if s.get("speaker") == target_speaker and s.get("detected_identity") is not None),
        None,
    )

    moved = 0
    for sub in subtitles:
        if str(sub.get("id")) not in id_set:
            continue
        sub["speaker"] = target_speaker
        sub["assigned_voice"] = target_voice
        sub["speaker_uncertain"] = False
        sub.pop("voice_override", None)
        if target_identity is not None:
            sub["detected_identity"] = target_identity
        else:
            sub.pop("detected_identity", None)
        moved += 1

    _rebuild_speaker_segments(subtitles, speakers)
    return moved


def rename_speaker(subtitles, speakers, old_name, new_name):
    """
    Safely renames a speaker key in speakers and updates all referencing subtitle lines
    while preserving all voice/profile/preview metadata and live segment references.
    """
    if old_name not in speakers:
        raise ValueError(f"Character '{old_name}' does not exist.")
    cleaned = (new_name or "").strip()
    if not cleaned:
        raise ValueError("Character name cannot be empty.")
    invalid_chars = set('/\\:*?"<>|[]')
    if any(ch in invalid_chars for ch in cleaned) or ".." in cleaned or cleaned.startswith("?"):
        raise ValueError("Character name contains invalid characters (avoid / \\ : * ? \" < > | [ ] and ..).")
    if cleaned == old_name:
        return 0
    if any(k != old_name and k.casefold() == cleaned.casefold() for k in speakers):
        raise ValueError(f"A character named '{cleaned}' already exists. Use 'Merge' to combine them.")

    speakers[cleaned] = speakers.pop(old_name)
    updated = 0
    for sub in subtitles:
        if sub.get("speaker") == old_name:
            sub["speaker"] = cleaned
            updated += 1

    _rebuild_speaker_segments(subtitles, speakers)
    return updated

def merge_continuous_subtitles(subtitles, max_gap=0.40, speakers=None):
    """
    Merges continuous subtitle lines if they share the exact same voice
    (or character) and occur consecutively within max_gap seconds.
    This produces a single unified synthesis request for natural, flowing speech.
    """
    if not subtitles:
        return []

    merged = []
    curr = dict(subtitles[0])
    curr_v = get_effective_voice_for_sub(curr, speakers)
    curr["assigned_voice"] = curr_v

    for nxt in subtitles[1:]:
        gap = nxt["start"] - curr["end"]
        nxt_v = get_effective_voice_for_sub(nxt, speakers)

        resolved_voice = curr.get("synthesis_voice")
        same_voice = (resolved_voice or curr_v) == nxt.get("synthesis_voice", nxt_v)
        same_speaker = (curr.get("speaker") == nxt.get("speaker"))
        same_identity = curr.get("detected_identity") == nxt.get("detected_identity")
        # A finite synthesis catalog can give distinct characters the same voice.
        unresolved = any(s.get("speaker_uncertain") and not s.get("detected_identity") for s in (curr, nxt))
        if same_speaker and same_identity and same_voice and not unresolved and -.05 <= gap <= max_gap:
            if "_sources" in curr:
                curr["_sources"] = curr["_sources"] + nxt["_sources"]
            curr["end"] = max(curr["end"], nxt["end"])
            curr["text"] = f"{curr['text'].strip()} {nxt['text'].strip()}"
            curr["assigned_voice"] = curr_v
        else:
            merged.append(curr)
            curr = dict(nxt)
            curr_v = nxt_v
            curr["assigned_voice"] = curr_v

    merged.append(curr)

    for idx, item in enumerate(merged):
        item["id"] = idx + 1

    return merged

