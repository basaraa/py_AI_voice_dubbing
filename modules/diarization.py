from modules.config import *
from modules.audio_utils import (
    run_cmd, trim_audio_silence, estimate_pitch_f0, clear_vram,
    scan_voices_directory, extract_audio_from_video, separate_sources,
    get_cached_tts_files
)

# ==============================================================================
# 3. SPEAKER DIARIZATION & AUTOMATIC VOICE ASSIGNMENT
# ==============================================================================

class OfflineSpeakerEncoder:
    def __init__(self, log_cb=print):
        self.backend = None
        self.encoder = None
        try:
            import onnxruntime as ort
            files = get_cached_tts_files(
                "onnx-community/wespeaker-voxceleb-resnet34-LM",
                ("onnx/model.onnx",),
                log_cb=log_cb,
            )
            model_path = str(files["onnx/model.onnx"])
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
                self.encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": DEVICE})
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
    base_dir = os.path.abspath(SPEAKER_PROFILES_DIR)
    target = os.path.abspath(os.path.join(base_dir, os.path.basename(filename)))
    if not (target == base_dir or target.startswith(base_dir + os.sep)):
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
                emb = np.load(npy_path)
                norm = np.linalg.norm(emb)
                if norm > 1e-8:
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
        embs.append(encoder.embed_utterance(chunk, sr=sr))

    if not embs:
        return None
    avg_emb = np.mean(np.stack(embs, axis=0), axis=0)
    avg_emb = (avg_emb / (np.linalg.norm(avg_emb) + 1e-8)).astype(np.float32)
    try:
        np.save(npy_path, avg_emb)
    except Exception as e:
        log_cb(f"[Profiles] Could not cache embedding for '{profile_name}': {e}")
    return avg_emb

def load_active_speaker_profiles(encoder, log_cb=print):
    """Returns list of active profile dicts: [{'name', 'voice', 'embedding'}]."""
    meta = load_speaker_profiles_meta()
    active = []
    for pname, info in sorted(meta.items()):
        if not info.get("enabled", True):
            continue
        fname = info.get("file", f"{pname}.wav")
        try:
            fpath = _safe_profile_path(fname)
        except ValueError:
            continue
        if not os.path.exists(fpath):
            continue
        emb = get_or_compute_profile_embedding(pname, fpath, encoder=encoder, log_cb=log_cb)
        if emb is not None:
            active.append({
                "name": pname,
                "voice": info.get("voice", "⚡ Supertonic [M1]"),
                "embedding": emb
            })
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
        trimmed = trim_audio_silence(wav_16k, 16000)
        return trimmed, 16000, 0.0
    except Exception:
        trimmed = trim_audio_silence(wav_16k, 16000)
        return trimmed, 16000, 0.5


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
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        log_cb(f"[Gender] Running batched neural gender pre-classification on {len(chunks_16k)} segments...")
        feature_extractor = AutoFeatureExtractor.from_pretrained(model_id, trust_remote_code=False)
        model = AutoModelForAudioClassification.from_pretrained(model_id, trust_remote_code=False)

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


def _build_contextual_embed_chunks(raw_chunks_16k, clean_durations, valid_indices, segments, max_gap=0.40, max_sec=3.0):
    """
    Concatenates adjacent short same-gender utterances (without dialogue dashes)
    to produce longer, more stable audio slices for speaker embedding extraction.
    """
    max_samples = int(16000 * max_sec)
    gap_pad = np.zeros(int(16000 * 0.05), dtype=np.float32)
    embed_chunks = []
    n_valid = len(raw_chunks_16k)

    def _starts_with_dash(seg_obj):
        txt = str(seg_obj.get("text", "") or "").lstrip()
        return txt.startswith("-") or txt.startswith("–")

    for pos in range(n_valid):
        base_chunk = raw_chunks_16k[pos]
        if clean_durations[pos] >= 1.0:
            embed_chunks.append(base_chunk)
            continue

        val_idx = valid_indices[pos]
        curr_seg = segments[val_idx]
        curr_gender = curr_seg.get("seg_gender")
        parts = [base_chunk]
        total_len = len(base_chunk)

        if pos > 0 and not _starts_with_dash(curr_seg):
            prev_idx = valid_indices[pos - 1]
            if prev_idx == val_idx - 1:
                prev_seg = segments[prev_idx]
                gap = float(curr_seg["start"]) - float(prev_seg["end"])
                prev_gender = prev_seg.get("seg_gender")
                if gap <= max_gap and (curr_gender is None or prev_gender is None or curr_gender == prev_gender):
                    prev_chunk = raw_chunks_16k[pos - 1]
                    if total_len + len(gap_pad) + len(prev_chunk) <= max_samples:
                        parts.insert(0, gap_pad)
                        parts.insert(0, prev_chunk)
                        total_len += len(gap_pad) + len(prev_chunk)

        if pos + 1 < n_valid:
            nxt_idx = valid_indices[pos + 1]
            if nxt_idx == val_idx + 1:
                nxt_seg = segments[nxt_idx]
                if not _starts_with_dash(nxt_seg):
                    gap = float(nxt_seg["start"]) - float(curr_seg["end"])
                    nxt_gender = nxt_seg.get("seg_gender")
                    if gap <= max_gap and (curr_gender is None or nxt_gender is None or curr_gender == nxt_gender):
                        nxt_chunk = raw_chunks_16k[pos + 1]
                        if total_len + len(gap_pad) + len(nxt_chunk) <= max_samples:
                            parts.append(gap_pad)
                            parts.append(nxt_chunk)

        embed_chunks.append(np.concatenate(parts).astype(np.float32) if len(parts) > 1 else base_chunk)

    return embed_chunks


def _center_and_normalize_features(features_list):
    """
    L2-normalizes speaker embeddings and gently subtracts 30% of the episode mean
    (when >= 6 segments) to reduce shared acoustics without collapsing unbalanced casts.
    """
    if not features_list:
        return []
    arr = np.array(features_list, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-8)
    if len(arr) >= 6:
        mean_vec = np.mean(arr, axis=0, keepdims=True)
        arr = arr - 0.30 * mean_vec
        norms2 = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = arr / np.maximum(norms2, 1e-8)
    return [arr[i] for i in range(len(arr))]


def _cluster_gender_partition(
    positions, features, clean_durations, speech_ratios, valid_indices, segments,
    gender_label, max_k=6, distance_threshold=0.52
):
    """
    Runs clean-first AgglomerativeClustering within a single gender partition.
    Returns list of cluster dicts: {'gender', 'members', 'centroid', 'duration'}.
    """
    if not positions:
        return []

    if len(positions) == 1:
        pos = positions[0]
        feat = features[pos]
        norm_feat = feat / (np.linalg.norm(feat) + 1e-8)
        seg = segments[valid_indices[pos]]
        return [{
            "gender": gender_label,
            "members": [pos],
            "centroid": norm_feat,
            "duration": max(0.0, float(seg["end"]) - float(seg["start"])),
        }]

    from sklearn.cluster import AgglomerativeClustering
    clean_positions = [
        p for p in positions
        if clean_durations[p] >= 1.2 and speech_ratios[p] >= 0.35
    ]
    if len(clean_positions) < 2:
        clean_positions = [
            p for p in positions
            if clean_durations[p] >= 0.6 and speech_ratios[p] >= 0.20
        ]
    if len(clean_positions) < 2:
        clean_positions = list(positions)

    clean_set = set(clean_positions)
    secondary_positions = [p for p in positions if p not in clean_set]

    clean_features = np.array([features[p] for p in clean_positions])
    clean_norms = np.linalg.norm(clean_features, axis=1, keepdims=True)
    clean_features = clean_features / np.maximum(clean_norms, 1e-8)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage="average",
    )
    labels = clustering.fit_predict(clean_features)

    clusters_by_id = {}
    for lab, pos in zip(labels, clean_positions):
        if lab not in clusters_by_id:
            clusters_by_id[lab] = {
                "gender": gender_label,
                "members": [],
                "duration": 0.0,
            }
        clusters_by_id[lab]["members"].append(pos)
        seg = segments[valid_indices[pos]]
        clusters_by_id[lab]["duration"] += max(0.0, float(seg["end"]) - float(seg["start"]))

    for c_info in clusters_by_id.values():
        vecs = np.array([features[p] / (np.linalg.norm(features[p]) + 1e-8) for p in c_info["members"]])
        c_vec = np.mean(vecs, axis=0)
        c_info["centroid"] = c_vec / (np.linalg.norm(c_vec) + 1e-8)

    cluster_list = list(clusters_by_id.values())
    for pos in secondary_positions:
        feat = features[pos]
        feat_norm = feat / (np.linalg.norm(feat) + 1e-8)
        best_c = max(cluster_list, key=lambda c: float(np.dot(feat_norm, c["centroid"])))
        best_c["members"].append(pos)
        seg = segments[valid_indices[pos]]
        best_c["duration"] += max(0.0, float(seg["end"]) - float(seg["start"]))

    return cluster_list


def _merge_similar_clusters(clusters, raw_features, centered_features=None, merge_threshold=0.72):
    """
    Iteratively merges same-gender clusters whose raw centroid cosine similarity >= merge_threshold.
    Keeps cluster['centroid'] updated in centered_features space for subsequent assignments.
    """
    if len(clusters) <= 1:
        return list(clusters)

    cent_feats = centered_features if centered_features is not None else raw_features

    def _mean_norm(feats, members):
        vecs = np.array([feats[p] / (np.linalg.norm(feats[p]) + 1e-8) for p in members])
        c_vec = np.mean(vecs, axis=0)
        return c_vec / (np.linalg.norm(c_vec) + 1e-8)

    merged = [dict(c, members=list(c["members"])) for c in clusters]
    raw_centroids = [_mean_norm(raw_features, c["members"]) for c in merged]

    while len(merged) > 1:
        best_pair = None
        best_sim = merge_threshold
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                if merged[i]["gender"] != merged[j]["gender"]:
                    continue
                sim = float(np.dot(raw_centroids[i], raw_centroids[j]))
                if sim >= best_sim:
                    best_sim = sim
                    best_pair = (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        merged[i]["members"].extend(merged[j]["members"])
        merged[i]["duration"] += merged[j]["duration"]
        raw_centroids[i] = _mean_norm(raw_features, merged[i]["members"])
        merged[i]["centroid"] = _mean_norm(cent_feats, merged[i]["members"])
        del merged[j]
        del raw_centroids[j]
    return merged


def classify_speakers_gender_neural(audio_data, sr, speakers, vad_model=None, log_cb=print):
    """
    Classifies each detected speaker's gender using a local Wav2Vec2 audio classifier
    on top 3-5 clean VAD-filtered samples per character, then immediately unloads VRAM.
    """
    if not speakers:
        return

    model_id = "prithivMLmods/Common-Voice-Gender-Detection"
    feature_extractor = None
    model = None
    try:
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        log_cb(f"[Gender] Loading neural gender classifier ({model_id})...")
        feature_extractor = AutoFeatureExtractor.from_pretrained(model_id, trust_remote_code=False)
        model = AutoModelForAudioClassification.from_pretrained(model_id, trust_remote_code=False)
        model.to(DEVICE)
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
            return

        max_samples = int(16000 * 6.0)
        for spk_id, spk_info in speakers.items():
            segs = spk_info.get("segments", [])
            if not segs:
                continue

            preferred = [s for s in segs if 0.5 <= (float(s["end"]) - float(s["start"])) <= 8.0]
            pool = preferred if preferred else segs
            pool = sorted(
                pool,
                key=lambda s: (float(s.get("speech_ratio", 0.0)), min(float(s["end"]) - float(s["start"]), 6.0)),
                reverse=True,
            )[:5]

            female_probs = []
            male_probs = []
            for seg in pool:
                s_idx = max(0, int(float(seg["start"]) * sr))
                e_idx = min(len(audio_data), int(float(seg["end"]) * sr))
                if e_idx <= s_idx:
                    continue
                clean_16k, _, _ = extract_speech_with_vad(audio_data[s_idx:e_idx], sr, vad_model=vad_model)
                if len(clean_16k) < int(16000 * 0.25):
                    continue
                clip = clean_16k[:max_samples]
                inputs = feature_extractor(clip, sampling_rate=16000, return_tensors="pt", padding=True)
                inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
                with torch.no_grad():
                    logits = model(**inputs).logits
                    probs = torch.nn.functional.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()
                del inputs, logits
                female_probs.append(float(probs[female_idx]))
                male_probs.append(float(probs[male_idx]))

            if female_probs and male_probs:
                avg_f = float(np.mean(female_probs))
                avg_m = float(np.mean(male_probs))
                if avg_f >= avg_m:
                    spk_info["neural_gender"] = "female"
                    spk_info["neural_gender_prob"] = avg_f
                else:
                    spk_info["neural_gender"] = "male"
                    spk_info["neural_gender_prob"] = avg_m
    except Exception as e:
        log_cb(f"[Gender] Neural gender classifier skipped ({e}); using F0 fallback.")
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
        dur = spk_info.get("total_duration", 0.0)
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

    # Assign Male voices M5, M2, M4, M3, M1 by duration
    for rank, (spk_id, spk_info, dur) in enumerate(male_speakers):
        v_idx = rank % len(SUPERTONIC_MALE_RANKED)
        chosen = SUPERTONIC_MALE_RANKED[v_idx]
        spk_info["supertonic_voice"] = chosen
        spk_info["assigned_voice"] = f"⚡ Supertonic [{chosen}]"
        for seg in spk_info.get("segments", []):
            seg["assigned_voice"] = f"⚡ Supertonic [{chosen}]"

    # Assign Female voices F4, F3, F2, F5, F1 by duration
    for rank, (spk_id, spk_info, dur) in enumerate(female_speakers):
        v_idx = rank % len(SUPERTONIC_FEMALE_RANKED)
        chosen = SUPERTONIC_FEMALE_RANKED[v_idx]
        spk_info["supertonic_voice"] = chosen
        spk_info["assigned_voice"] = f"⚡ Supertonic [{chosen}]"
        for seg in spk_info.get("segments", []):
            seg["assigned_voice"] = f"⚡ Supertonic [{chosen}]"


def diarize_segments_direct(audio_path, segments, max_speakers=6, log_cb=print, profile="asia", similarity_threshold=0.50, active_profiles=None):
    log_cb(f"[Diarization] Starting character analysis (Priority: speech duration, max {max_speakers} characters)...")
    
    audio_data, sr = sf.read(audio_path)
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)

    vad_model = load_silero_vad_model(log_cb=log_cb)

    # Stage 1 (CPU): Silero VAD slicing with overlap clamping
    valid_indices = []
    pitches = []
    speech_ratios = []
    clean_durations = []
    raw_chunks_16k = []

    for seg in segments:
        seg["speaker"] = None
        seg["f0"] = 140.0
        seg["seg_gender"] = None
        seg["seg_female_prob"] = 0.5

    for idx, seg in enumerate(segments):
        s_time = float(seg["start"])
        e_time = float(seg["end"])
        if idx > 0:
            prev_end = float(segments[idx - 1]["end"])
            if prev_end > s_time:
                mid_s = 0.5 * (prev_end + s_time)
                if e_time - mid_s >= 0.20:
                    s_time = mid_s
        if idx + 1 < len(segments):
            next_start = float(segments[idx + 1]["start"])
            if next_start < e_time:
                mid_e = 0.5 * (next_start + e_time)
                if mid_e - s_time >= 0.20:
                    e_time = mid_e

        dur = e_time - s_time
        if dur < 0.18:
            continue

        s_samp = max(0, int(s_time * sr))
        e_samp = min(len(audio_data), int(e_time * sr))
        raw_chunk = audio_data[s_samp:e_samp].astype(np.float32)
        chunk, chunk_sr, speech_ratio = extract_speech_with_vad(raw_chunk, sr, vad_model=vad_model)
        seg["speech_ratio"] = speech_ratio

        if len(chunk) < int(chunk_sr * 0.15):
            continue

        pitches.append(estimate_pitch_f0(chunk, sr=chunk_sr))
        speech_ratios.append(speech_ratio)
        clean_durations.append(len(chunk) / float(chunk_sr))
        raw_chunks_16k.append(chunk)
        valid_indices.append(idx)

    # Stage 2 (GPU/CPU): Batched neural gender pre-classification
    seg_genders = classify_segments_gender_neural_batched(raw_chunks_16k, log_cb=log_cb, batch_size=16)
    for pos, val_idx in enumerate(valid_indices):
        g_lbl, f_prob = seg_genders[pos]
        segments[val_idx]["seg_gender"] = g_lbl
        segments[val_idx]["seg_female_prob"] = f_prob

    # Stage 3 (CPU): Contextual merging of short adjacent same-gender utterances
    embed_chunks_16k = _build_contextual_embed_chunks(
        raw_chunks_16k, clean_durations, valid_indices, segments, max_gap=0.40, max_sec=3.0
    )
    del raw_chunks_16k

    # Stage 4 (GPU/CPU): Speaker embeddings + Known Voice Profiles
    encoder = OfflineSpeakerEncoder(log_cb=log_cb)
    if encoder.backend == "fallback":
        del embed_chunks_16k
        for seg in segments:
            seg["speaker"] = "Speaker_01"
            seg["f0"] = 140.0
        spks = build_speakers_dict(segments)
        assign_supertonic_voices_to_speakers(spks, profile=profile)
        if vad_model is not None:
            del vad_model
        return segments, spks

    if active_profiles is None:
        active_profiles = load_active_speaker_profiles(encoder, log_cb=log_cb)

    if active_profiles:
        log_cb(f"[Profiles] Loaded {len(active_profiles)} active voice profile(s) (threshold={similarity_threshold:.2f}).")

    features = []
    kept_valid_indices = []
    kept_pitches = []
    kept_speech_ratios = []
    kept_clean_durations = []

    for pos, chunk in enumerate(embed_chunks_16k):
        try:
            emb = encoder.embed_utterance(chunk, sr=16000)
            features.append(emb)
            kept_valid_indices.append(valid_indices[pos])
            kept_pitches.append(pitches[pos])
            kept_speech_ratios.append(speech_ratios[pos])
            kept_clean_durations.append(clean_durations[pos])
            if len(features) % 50 == 0:
                clear_vram()
        except Exception:
            continue

    del embed_chunks_16k, encoder
    clear_vram()

    valid_indices = kept_valid_indices
    pitches = kept_pitches
    speech_ratios = kept_speech_ratios
    clean_durations = kept_clean_durations

    # Stage 5 (CPU): Profile matching, mean centering, spectral clustering & centroid merging
    matched_profile_map = {}
    unmatched_positions = []
    profile_hit_counts = {}

    for pos, val_idx in enumerate(valid_indices):
        feat = features[pos]
        feat_norm = feat / (np.linalg.norm(feat) + 1e-8)
        best_prof = None
        best_sim = -1.0

        if active_profiles:
            for prof in active_profiles:
                sim = float(np.dot(feat_norm, prof["embedding"]))
                if sim > best_sim:
                    best_sim = sim
                    best_prof = prof

        if best_prof is not None and best_sim >= similarity_threshold:
            pname = best_prof["name"]
            segments[val_idx]["speaker"] = pname
            segments[val_idx]["f0"] = pitches[pos]
            segments[val_idx]["assigned_voice"] = best_prof["voice"]
            matched_profile_map[pname] = best_prof
            profile_hit_counts[pname] = profile_hit_counts.get(pname, 0) + 1
        else:
            unmatched_positions.append(pos)

    if profile_hit_counts:
        summary = ", ".join(f"{k}: {v} lines" for k, v in sorted(profile_hit_counts.items()))
        log_cb(f"[Profiles] Matched lines -> {summary}")

    if len(unmatched_positions) > 1:
        centered_features = _center_and_normalize_features(features)

        male_pos = []
        female_pos = []
        ambig_pos = []
        for pos in unmatched_positions:
            val_idx = valid_indices[pos]
            g_lbl = segments[val_idx]["seg_gender"]
            f_prob = float(segments[val_idx]["seg_female_prob"])
            if g_lbl is not None and f_prob <= 0.25:
                male_pos.append(pos)
            elif g_lbl is not None and f_prob >= 0.75:
                female_pos.append(pos)
            else:
                ambig_pos.append(pos)

        male_clusters = _cluster_gender_partition(
            male_pos, centered_features, clean_durations, speech_ratios, valid_indices, segments,
            gender_label="male", max_k=max_speakers, distance_threshold=0.52
        )
        female_clusters = _cluster_gender_partition(
            female_pos, centered_features, clean_durations, speech_ratios, valid_indices, segments,
            gender_label="female", max_k=max_speakers, distance_threshold=0.52
        )

        male_clusters = _merge_similar_clusters(male_clusters, features, centered_features, merge_threshold=0.72)
        female_clusters = _merge_similar_clusters(female_clusters, features, centered_features, merge_threshold=0.72)

        if not male_clusters and not female_clusters:
            all_clusters = _cluster_gender_partition(
                ambig_pos, centered_features, clean_durations, speech_ratios, valid_indices, segments,
                gender_label="unknown", max_k=max_speakers, distance_threshold=0.52
            )
            all_clusters = _merge_similar_clusters(all_clusters, features, centered_features, merge_threshold=0.72)
            ambig_pos = []
        else:
            all_clusters = male_clusters + female_clusters

        # Profile centroid back-matching: absorb clusters whose raw centroid matches a Known Voice Profile
        if active_profiles and all_clusters:
            back_thresh = max(0.40, float(similarity_threshold) - 0.05)
            remaining_clusters = []
            for c_info in all_clusters:
                raw_vecs = np.array([
                    features[p] / (np.linalg.norm(features[p]) + 1e-8)
                    for p in c_info["members"]
                ])
                raw_centroid = np.mean(raw_vecs, axis=0)
                raw_centroid = raw_centroid / (np.linalg.norm(raw_centroid) + 1e-8)
                best_prof = None
                best_sim = -1.0
                for prof in active_profiles:
                    sim = float(np.dot(raw_centroid, prof["embedding"]))
                    if sim > best_sim:
                        best_sim = sim
                        best_prof = prof
                if best_prof is not None and best_sim >= back_thresh:
                    pname = best_prof["name"]
                    matched_profile_map[pname] = best_prof
                    for pos in c_info["members"]:
                        val_idx = valid_indices[pos]
                        segments[val_idx]["speaker"] = pname
                        segments[val_idx]["f0"] = pitches[pos]
                        segments[val_idx]["assigned_voice"] = best_prof["voice"]
                    log_cb(f"[Profiles] Cluster ({len(c_info['members'])} lines, sim={best_sim:.2f}) absorbed into profile '{pname}'.")
                else:
                    remaining_clusters.append(c_info)
            male_clusters = [c for c in remaining_clusters if c["gender"] == "male"]
            female_clusters = [c for c in remaining_clusters if c["gender"] == "female"]
            all_clusters = remaining_clusters

        if all_clusters:
            male_clusters.sort(key=lambda c: c["duration"], reverse=True)
            female_clusters.sort(key=lambda c: c["duration"], reverse=True)

            top_clusters = []
            if male_clusters and female_clusters and max_speakers >= 2:
                top_clusters.append(male_clusters[0])
                top_clusters.append(female_clusters[0])
                remaining = [c for c in (male_clusters[1:] + female_clusters[1:])]
                remaining.sort(key=lambda c: c["duration"], reverse=True)
                top_clusters.extend(remaining[:max(0, max_speakers - 2)])
            else:
                all_clusters.sort(key=lambda c: c["duration"], reverse=True)
                top_clusters = all_clusters[:max_speakers]

            top_set = {id(c) for c in top_clusters}
            overflow_clusters = [c for c in all_clusters if id(c) not in top_set]

            # Reassign overflow clusters strictly within their own gender partition when possible
            for ov in overflow_clusters:
                same_gender_targets = [c for c in top_clusters if c["gender"] == ov["gender"]]
                targets = same_gender_targets if same_gender_targets else top_clusters
                for pos in ov["members"]:
                    feat_norm = centered_features[pos]
                    best_c = max(targets, key=lambda c: float(np.dot(feat_norm, c["centroid"])))
                    best_c["members"].append(pos)
                    seg = segments[valid_indices[pos]]
                    best_c["duration"] += max(0.0, float(seg["end"]) - float(seg["start"]))

            # Assign ambiguous segments to closest kept centroid across all genders
            for pos in ambig_pos:
                feat_norm = centered_features[pos]
                best_c = max(top_clusters, key=lambda c: float(np.dot(feat_norm, c["centroid"])))
                best_c["members"].append(pos)
                seg = segments[valid_indices[pos]]
                best_c["duration"] += max(0.0, float(seg["end"]) - float(seg["start"]))

            top_clusters.sort(key=lambda c: c["duration"], reverse=True)
            for rank, c_info in enumerate(top_clusters):
                spk_name = f"Speaker_{rank + 1:02d}"
                for pos in c_info["members"]:
                    val_idx = valid_indices[pos]
                    segments[val_idx]["speaker"] = spk_name
                    segments[val_idx]["f0"] = pitches[pos]
        elif ambig_pos:
            for pos in ambig_pos:
                val_idx = valid_indices[pos]
                segments[val_idx]["speaker"] = "Speaker_01"
                segments[val_idx]["f0"] = pitches[pos]
    elif len(unmatched_positions) == 1:
        val_idx = valid_indices[unmatched_positions[0]]
        segments[val_idx]["speaker"] = "Speaker_01"
        segments[val_idx]["f0"] = pitches[unmatched_positions[0]]

    # 3. Gender-aware contextual fallback: assign short/unembedded lines to nearest neighbor
    assigned_indices = [i for i, seg in enumerate(segments) if seg.get("speaker") is not None]
    for idx, seg in enumerate(segments):
        if seg["speaker"] is not None:
            continue
        if assigned_indices:
            seg_mid = 0.5 * (float(seg["start"]) + float(seg["end"]))
            seg_g = seg.get("seg_gender")
            pool = assigned_indices
            if seg_g is not None:
                same_g_pool = [j for j in assigned_indices if segments[j].get("seg_gender") == seg_g]
                if same_g_pool:
                    pool = same_g_pool
            best_neighbor_idx = min(
                pool,
                key=lambda j: (
                    max(0.0, float(segments[j]["start"]) - float(seg["end"]), float(seg["start"]) - float(segments[j]["end"])),
                    abs(0.5 * (float(segments[j]["start"]) + float(segments[j]["end"])) - seg_mid),
                ),
            )
            neighbor = segments[best_neighbor_idx]
            seg["speaker"] = neighbor["speaker"]
            seg["f0"] = neighbor.get("f0", 140.0)
            if neighbor.get("assigned_voice"):
                seg["assigned_voice"] = neighbor["assigned_voice"]
        else:
            seg["speaker"] = "Speaker_01"
            seg["f0"] = 120.0
            seg["assigned_voice"] = "⚡ Supertonic [M1]"

    speakers = build_speakers_dict(segments)

    # Lock profile-matched speakers before assigning Supertonic defaults to remaining characters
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
            if "klon" in v_str.lower() or "clone" in v_str.lower():
                for vname, vpath in voices_dict.items():
                    if vname.lower() in v_str.lower():
                        spk_info["custom_voice_path"] = vpath
                        break
            for seg in spk_info.get("segments", []):
                seg["assigned_voice"] = v_str

    missing_gender_speakers = {}
    for spk_id, spk_info in speakers.items():
        weighted_sum = 0.0
        total_w = 0.0
        for s in spk_info.get("segments", []):
            if s.get("seg_gender") is not None:
                dur = max(0.1, float(s["end"]) - float(s["start"]))
                sr_w = max(0.1, float(s.get("speech_ratio", 0.5)))
                w = dur * sr_w
                weighted_sum += w * float(s.get("seg_female_prob", 0.5))
                total_w += w
        if total_w > 0.0:
            avg_f = weighted_sum / total_w
            if avg_f >= 0.5:
                spk_info["neural_gender"] = "female"
                spk_info["neural_gender_prob"] = float(avg_f)
            else:
                spk_info["neural_gender"] = "male"
                spk_info["neural_gender_prob"] = float(1.0 - avg_f)
        else:
            missing_gender_speakers[spk_id] = spk_info

    if missing_gender_speakers:
        classify_speakers_gender_neural(audio_data, sr, missing_gender_speakers, vad_model=vad_model, log_cb=log_cb)
    if vad_model is not None:
        del vad_model

    assign_supertonic_voices_to_speakers(speakers, profile=profile)

    for spk_id, info in sorted(speakers.items(), key=lambda x: x[1]["total_duration"], reverse=True):
        f0_val = info.get("avg_f0", 140.0)
        gender_str = "Female 👩" if info.get("is_female") else "Male 👨"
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
        clean_pitches = [
            s["f0"] for s in spk_info["segments"]
            if "f0" in s and 65.0 < s["f0"] < 350.0 and float(s.get("speech_ratio", 0.5)) >= 0.35
        ]
        pitches = clean_pitches or [s["f0"] for s in spk_info["segments"] if "f0" in s and 65.0 < s["f0"] < 350.0]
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
    """
    Extracts representative clean voice samples for each detected character for UI previews.
    """
    audio_data, sr = sf.read(audio_path)
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)

    os.makedirs(output_dir, exist_ok=True)
    all_segs = []
    for spk_id, spk_info in speakers.items():
        for s in spk_info["segments"]:
            all_segs.append((s["start"], s["end"], spk_id, s))

    all_segs.sort(key=lambda x: x[0])

    for spk_id, spk_info in speakers.items():
        candidates = [s for s in spk_info["segments"] if 2.0 <= (s["end"] - s["start"]) <= 8.0]
        candidates.sort(key=lambda x: (x["end"] - x["start"]), reverse=True)
        best_chunk = None

        for seg in candidates:
            s_samp = max(0, int(seg["start"] * sr))
            e_samp = min(len(audio_data), int(seg["end"] * sr))
            clean_c = trim_audio_silence(audio_data[s_samp:e_samp], sr)
            if len(clean_c) >= int(sr * 2.5):
                best_chunk = clean_c[:int(sr * 7.0)]
                break

        if best_chunk is None and spk_info["segments"]:
            sorted_all = sorted(spk_info["segments"], key=lambda x: (x["end"] - x["start"]), reverse=True)
            seg = sorted_all[0]
            s_samp = max(0, int(seg["start"] * sr))
            e_samp = min(len(audio_data), int(seg["end"] * sr))
            best_chunk = trim_audio_silence(audio_data[s_samp:e_samp], sr)

        if best_chunk is None or len(best_chunk) == 0:
            best_chunk = np.zeros(int(sr * 3.0), dtype=np.float32)

        out_file = os.path.join(output_dir, f"{spk_id}_clean_voice.wav")
        sf.write(out_file, best_chunk, sr)
        spk_info["preview_file"] = out_file
        if not spk_info.get("voice_path"):
            spk_info["voice_path"] = out_file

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
        if resolved_voice == ("edge", None, None):
            same_voice = same_voice and same_speaker

        # Merge if they share the same voice (or same speaker with non-conflicting voice) and gap is small
        if (same_voice or (same_speaker and not curr_v)) and gap <= max_gap and gap >= -0.05:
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

