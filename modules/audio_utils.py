from modules.config import *
from pathlib import Path

# ==============================================================================
# 1. AUDIO & SYSTEM UTILITIES
# ==============================================================================

def run_cmd(cmd, check=True):
    startupinfo = None
    if os.name == 'nt':
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, startupinfo=startupinfo, shell=False)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nStderr: {p.stderr}")
    return p

def convert_to_mp3_160k(input_audio, output_mp3):
    cmd = [
        "ffmpeg", "-y", "-i", input_audio,
        "-codec:a", "libmp3lame",
        "-b:a", "160k",
        "-ar", "44100",
        output_mp3
    ]
    run_cmd(cmd)
    return output_mp3

def trim_audio_silence(audio_arr, sr, db_thresh=26):
    if len(audio_arr) == 0:
        return audio_arr
    energy = np.abs(audio_arr)
    max_e = np.max(energy)
    if max_e == 0:
        return audio_arr
    thresh = max_e * (10 ** (-db_thresh / 20))
    indices = np.where(energy > thresh)[0]
    if len(indices) == 0:
        return audio_arr
    pad_s = int(sr * 0.04)
    pad_e = int(sr * 0.06)
    start_idx = max(0, indices[0] - pad_s)
    end_idx = min(len(audio_arr), indices[-1] + pad_e)
    res = audio_arr[start_idx:end_idx]
    return res if len(res) > int(sr * 0.08) else audio_arr

def estimate_pitch_f0(audio_chunk, sr=SAMPLE_RATE):
    """
    Estimates the fundamental frequency (F0) of voice using autocorrelation.
    Optimized with 4096-sample window and energy gating for high accuracy
    across tonal and pitch-accent languages (Chinese, Japanese, Korean) and short utterances.
    """
    if len(audio_chunk) < int(sr * 0.15):
        return 140.0

    chunk = audio_chunk.astype(np.float32)
    chunk -= np.mean(chunk)

    # Energetický prah – preskočíme tiché úseky (nie sú vokál)
    rms = np.sqrt(np.mean(chunk ** 2))
    if rms < 5e-4:
        return 140.0

    # Okno 4096 pre spoľahlivejší odhad (256 ms @ 16kHz)
    window_len = min(len(chunk), 4096)
    # Viac krokov cez segment – 8 prekrývajúcich sa okien
    n_steps = 8
    step = max(1, (len(chunk) - window_len) // max(1, n_steps - 1))
    measured_pitches = []

    min_lag = max(1, int(sr / 350))   # ~350 Hz horný limit
    max_lag = min(window_len - 1, int(sr / 65))  # ~65 Hz spodný limit

    for start_pos in range(0, len(chunk) - window_len + 1, step):
        seg = chunk[start_pos:start_pos + window_len].copy()
        seg -= np.mean(seg)
        seg_rms = np.sqrt(np.mean(seg ** 2))
        if seg_rms < 3e-4:
            continue

        # Hann okno pre potlačenie spektrálneho úniku
        seg *= np.hanning(len(seg))

        n = len(seg)
        n_fft = 2 ** int(np.ceil(np.log2(2 * n - 1)))
        fx = np.fft.rfft(seg, n_fft)
        corr = np.fft.irfft(fx * np.conj(fx))[:n]

        if min_lag >= max_lag:
            continue

        region = corr[min_lag:max_lag]
        peak_rel = int(np.argmax(region))
        peak = min_lag + peak_rel

        # Parabolic interpolation for sub-sample accuracy
        if 0 < peak_rel < len(region) - 1:
            y0, y1, y2 = region[peak_rel - 1], region[peak_rel], region[peak_rel + 1]
            denom = (2 * y1 - y0 - y2)
            if denom > 1e-10:
                delta = 0.5 * (y0 - y2) / denom
                peak = min_lag + peak_rel + delta

        if peak > 0:
            # Pomer peak/zero-lag pre filtrovanie slabých koreláciái
            strength = corr[int(peak)] / (corr[0] + 1e-9)
            if strength > 0.15:  # minimálna sila korelácie
                pitch = float(sr / peak)
                if 65.0 <= pitch <= 350.0:
                    measured_pitches.append(pitch)

    if not measured_pitches:
        return 140.0

    # Percentil 25–75 pre robustnosť (odstráni outliere z tónových jazykov)
    arr = np.array(measured_pitches)
    p25, p75 = np.percentile(arr, 25), np.percentile(arr, 75)
    robust = arr[(arr >= p25) & (arr <= p75)]
    if len(robust) == 0:
        robust = arr

    return float(np.clip(np.median(robust), 65.0, 350.0))

def get_vram_status():
    torch = sys.modules.get("torch")
    if torch is None or not hasattr(torch, "cuda"):
        from modules.ai_worker import memory_status
        return memory_status()
    if torch.cuda.is_initialized():
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)
        total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        return f"VRAM: {allocated:.2f}GB / {total:.2f}GB"
    return "Device: CPU / ONNX (Optimalizované)"

def clear_vram():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_initialized():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass

def get_audio_duration(file_path):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", file_path]
    try:
        res = run_cmd(cmd)
        return float(res.stdout.strip())
    except Exception:
        data, sr = sf.read(file_path)
        return len(data) / sr

def format_timestamp_srt(seconds):
    millis = int((seconds - int(seconds)) * 1000)
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{millis:03d}"

def parse_timestamp_srt(ts_str):
    ts_str = ts_str.strip().replace(',', '.')
    parts = ts_str.split(':')
    if len(parts) == 3:
        h, m, s = parts
        return float(h) * 3600 + float(m) * 60 + float(s)
    elif len(parts) == 2:
        m, s = parts
        return float(m) * 60 + float(s)
    return float(ts_str)

# ==============================================================================
# SPOLOČNÉ SPRÁVCOVSKÉ FUNKCIE PRE HLASY A TRANSKRIPCIU (.txt)
# ==============================================================================

def scan_voices_directory():
    os.makedirs(VOICES_DIR, exist_ok=True)
    valid_exts = ('.wav', '.mp3', '.flac', '.ogg', '.m4a')
    voices = {}
    for f in sorted(os.listdir(VOICES_DIR)):
        if f.lower().endswith(valid_exts):
            name = os.path.splitext(f)[0]
            voices[name] = os.path.join(VOICES_DIR, f)
    return voices

def get_or_create_reference_transcription(voice_audio_path, log_cb=print):
    """
    Verifies the existence of a companion voicename.txt file for reference voice cloning (voices/*.mp3, *.wav).
    If it exists and is not empty, loads and returns its text.
    If it does not exist, automatically invokes Whisper (faster-whisper) to transcribe the speech,
    saves the transcription into voicename.txt (UTF-8 encoded), and returns the transcribed text.
    Subsequent runs load the text directly from the companion file without invoking Whisper again.
    """
    if not voice_audio_path or not os.path.exists(voice_audio_path):
        return ""

    base_path, _ = os.path.splitext(voice_audio_path)
    txt_path = base_path + ".txt"

    # 1. Existujúci .txt súbor
    if os.path.exists(txt_path):
        try:
            with open(txt_path, "r", encoding="utf-8-sig", errors="ignore") as f:
                content = f.read().strip()
            if content:
                log_cb(f"[Custom Voice] Using existing transcription from '{os.path.basename(txt_path)}'")
                return content
        except Exception as e:
            log_cb(f"[Warning] Failed to load {txt_path}: {e}")

    # 2. Whisper transcription when companion .txt is absent
    log_cb(f"[Custom Voice] Transcription for '{os.path.basename(voice_audio_path)}' not found. Transcribing with Whisper...")
    try:
        from modules.ai_runtime import DEVICE
        from faster_whisper import WhisperModel
        whisper = WhisperModel("medium", device=DEVICE, compute_type="float16" if "cuda" in DEVICE else "int8")
        segments, _ = whisper.transcribe(voice_audio_path, vad_filter=True)
        transcribed_text = " ".join([s.text.strip() for s in segments if s.text.strip()]).strip()
        del whisper
        clear_vram()

        if transcribed_text:
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(transcribed_text)
            log_cb(f"[Custom Voice] Transcription created and saved to '{os.path.basename(txt_path)}' ({len(transcribed_text)} characters).")
            return transcribed_text
        else:
            log_cb(f"[Warning] Whisper detected no speech in '{os.path.basename(voice_audio_path)}'.")
            return ""
    except Exception as e:
        log_cb(f"[Warning] Whisper transcription error for {voice_audio_path}: {e}")
        return ""

def load_voice_usage_counts(usage_file=None):
    """Loads persistent voice selection counts from voice_usage.json."""
    target_file = usage_file or VOICE_USAGE_FILE
    if not target_file or not os.path.exists(target_file):
        return {}
    try:
        with open(target_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        return {str(k): int(v) for k, v in data.items() if isinstance(v, (int, float)) and int(v) > 0}
    except Exception:
        return {}


def record_voice_usage(voice_label, usage_file=None):
    """Increments and persists usage count for the given voice label."""
    label = (voice_label or "").strip()
    if not label:
        return
    target_file = usage_file or VOICE_USAGE_FILE
    counts = load_voice_usage_counts(target_file)
    counts[label] = int(counts.get(label, 0)) + 1
    try:
        parent = os.path.dirname(os.path.abspath(target_file))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(target_file, "w", encoding="utf-8") as f:
            json.dump(counts, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def sort_voice_catalog_by_usage(catalog, usage_counts=None):
    """Sorts voice labels by descending usage count, then alphabetically by clean name."""
    counts = usage_counts if usage_counts is not None else load_voice_usage_counts()
    return sorted(
        list(catalog),
        key=lambda label: (
            -int(counts.get(label, 0)),
            re.sub(r'^[^\w]+', '', str(label)).strip().lower(),
        ),
    )


def get_all_available_voices(target_lang="cs", sort_by_usage=True, usage_file=None):
    """
    Returns (catalog_list, voice_map) for voice selection dropdowns:
    - ⚡ [Supertonic] M1...M5, F1...F5 (local ONNX neural voices)
    - 🎙️ [Edge] ... (high-quality Microsoft Edge neural voices for selected language)
    - 🧬 [Clone] ... (custom voice clones located in ./voices/)
    """
    catalog = []
    v_map = {}

    # 1. Supertonic voices (always available locally)
    for label, v_id in SUPERTONIC_VOICE_CATALOG:
        disp = f"⚡ [Supertonic] {label}"
        catalog.append(disp)
        v_map[disp] = {"type": "supertonic", "voice_id": v_id, "label": disp}

    # 2. Edge-TTS voices (high-quality online neural voices)
    lang_code = target_lang.split()[0].lower() if target_lang else "cs"
    if lang_code in EDGE_TTS_VOICE_CATALOG:
        for disp_name, v_id in EDGE_TTS_VOICE_CATALOG[lang_code]:
            disp = f"🎙️ [Edge] {disp_name}"
            catalog.append(disp)
            v_map[disp] = {"type": "edge", "voice_id": v_id, "label": disp}
    else:
        for disp_name, v_id in EDGE_TTS_VOICE_CATALOG.get("cs", []):
            disp = f"🎙️ [Edge] {disp_name}"
            catalog.append(disp)
            v_map[disp] = {"type": "edge", "voice_id": v_id, "label": disp}

    # 3. Custom cloned voices from ./voices/
    v_dict = scan_voices_directory()
    for vname, vpath in v_dict.items():
        disp = f"🧬 [Klon] {vname}"
        catalog.append(disp)
        v_map[disp] = {"type": "clone", "path": vpath, "voice_id": vname, "label": disp}

    if sort_by_usage:
        catalog = sort_voice_catalog_by_usage(catalog, load_voice_usage_counts(usage_file))

    return catalog, v_map

def get_narration_voice_catalog(target_lang, sort_by_usage=True, usage_file=None):
    """Include voices synthesized directly by the local models in Tab 2."""
    catalog, voice_map = get_all_available_voices(target_lang, sort_by_usage=False)
    if target_lang in ("cs", "ja"):
        chatterbox_label = "Chatterbox V3" if target_lang == "ja" else "Chatterbox Czech (Community)"
        catalog[1:1] = ("Higgs TTS 3", chatterbox_label)
        for label, engine in (("Higgs TTS 3", "higgs"), (chatterbox_label, "chatterbox")):
            voice_map[label] = {"type": engine, "label": label}
    if sort_by_usage:
        catalog = sort_voice_catalog_by_usage(catalog, load_voice_usage_counts(usage_file))
    return catalog, voice_map


def resolve_voice_for_subtitle(assigned_voice_str, spk, state, lang_code="cs",
                               default_engine="supertonic", clone_engine="higgs",
                               voice_override=False, voices=None):
    """
    Evaluates the assigned voice string for a subtitle line or falls back to the character's default voice.
    Returns a tuple: (engine_type, explicit_voice, ref_voice_wav)
    Explicit line voices take precedence over the character and engine defaults.
    """
    speakers = state.get("data", {}).get("speakers", {})
    spk_info = speakers.get(spk, {})
    label = (assigned_voice_str or "").strip()
    if spk_info.get("is_profile") and not voice_override:
        label = spk_info.get("assigned_voice") or label
        voice_override = True
    custom_voice = spk_info.get("custom_voice_path")
    supertonic_voice = spk_info.get("supertonic_voice") or (
        "F1" if spk_info.get("avg_f0", 140.0) >= 175.0 else "M1"
    )

    clone_label = re.search(r"\[(?:clone|klon)\]\s*(.+)", label, re.IGNORECASE)
    if clone_label:
        name = clone_label.group(1).casefold()
        catalog = scan_voices_directory() if voices is None else voices
        ref_voice = next((path for voice, path in catalog.items() if voice.casefold() == name), None)
        if ref_voice or custom_voice:
            return clone_engine, None, ref_voice or custom_voice
        raise ValueError(f"Reference voice '{clone_label.group(1)}' was not found for {spk}.")

    automatic_voice = not voice_override and label == f"⚡ Supertonic [{supertonic_voice}]"
    if not label or automatic_voice:
        if custom_voice:
            return clone_engine, None, custom_voice
        if default_engine in ("higgs", "chatterbox", "xtts"):
            reference = next((path for path in (spk_info.get("voice_path"), spk_info.get("preview_file"))
                              if path and os.path.isfile(path)), None)
            return default_engine, None, reference
        if default_engine == "edge":
            return "edge", None, None

    # Supertonic
    if "supertonic" in label.lower() or re.search(r'\b([MF][1-5])\b', label):
        m = re.search(r'\b([MF][1-5])\b', label)
        st_id = m.group(1) if m else spk_info.get("supertonic_voice", "M1")
        return "supertonic", st_id, None

    # Edge-TTS
    if "edge" in label.lower() or "neural" in label.lower():
        for entries in EDGE_TTS_VOICE_CATALOG.values():
            for display, voice_id in entries:
                if label == f"🎙️ [Edge] {display}":
                    return "edge", voice_id, None
        m = re.search(r'([a-z]{2}-[A-Z]{2}-\w+Neural)', label)
        if m:
            return "edge", m.group(1), None
        avg_f0 = spk_info.get("avg_f0", 140.0)
        is_fem = avg_f0 >= 175.0
        if lang_code == "cs":
            return "edge", "cs-CZ-VlastaNeural" if is_fem else "cs-CZ-AntoninNeural", None
        elif lang_code == "sk":
            return "edge", "sk-SK-ViktoriaNeural" if is_fem else "sk-SK-LukasNeural", None
        elif lang_code == "ja":
            return "edge", "ja-JP-NanamiNeural" if is_fem else "ja-JP-KeitaNeural", None
        else:
            return "edge", "en-US-JennyNeural" if is_fem else "en-US-GuyNeural", None

    if custom_voice:
        return clone_engine, None, custom_voice
    return "supertonic", supertonic_voice, None


def validate_dubbing_reference(reference, state):
    """Keep local synthesis references within the voice library or project samples."""
    path = Path(reference).resolve(strict=True)
    allowed_folders = [VOICES_DIR]
    project_samples = state.get("folders", {}).get("speakers")
    if project_samples:
        allowed_folders.append(project_samples)
    if not path.is_file() or not any(path.is_relative_to(Path(folder).resolve()) for folder in allowed_folders):
        raise ValueError("Reference audio must be in the voices folder or the project's speaker folder.")
    return str(path)


def convert_dubbing_reference(reference, output_path):
    """Prepare a short mono PCM reference for a local voice model."""
    run_cmd(["ffmpeg", "-y", "-i", reference, "-t", "10",
             "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(output_path)])


def get_cached_tts_files(repo_id, filenames, log_cb=print, revision=None):
    """Fetch missing model files into the standard Hugging Face cache."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    files = {}
    for filename in filenames:
        options = {"repo_id": repo_id, "filename": filename, "revision": revision, "token": False}
        try:
            path = hf_hub_download(**options, local_files_only=True)
        except LocalEntryNotFoundError:
            log_cb(f"[Model Download] {repo_id}/{filename}")
            path = hf_hub_download(**options)
        files[filename] = Path(path)
    return files

def sort_treeview(tree, col, sort_state_dict):
    """
    Sorts items in ttk.Treeview by column.
    Supports numerical sorting (ID), chronological sorting (time), and alphabetical sorting (text, character, voice).
    Toggles ascending / descending order on repeated clicks.
    """
    reverse = sort_state_dict["reverse"] if sort_state_dict.get("col") == col else False
    sort_state_dict["col"] = col
    sort_state_dict["reverse"] = not reverse

    items = [(tree.set(k, col), k) for k in tree.get_children('')]
    if col == "id":
        items.sort(key=lambda t: int(t[0]) if str(t[0]).isdigit() else 0, reverse=not reverse)
    elif col == "time":
        def get_start(val):
            try:
                part = val.split("-->")[0].strip()
                return parse_timestamp_srt(part)
            except Exception:
                return 0.0
        items.sort(key=lambda t: get_start(t[0]), reverse=not reverse)
    else:
        items.sort(key=lambda t: str(t[0]).lower(), reverse=not reverse)

    for index, (val, k) in enumerate(items):
        tree.move(k, '', index)

# ==============================================================================
# 2. AUDIO EXTRACTION & DEMUCS SEPARATION
# ==============================================================================

def get_video_audio_tracks(video_path):
    """
    Probes audio streams in a video/audio file using ffprobe.
    Returns a list of dicts with 0-based audio stream index, codec, language, title, and is_ai_dub flag.
    """
    tracks = []
    if not video_path or not os.path.exists(video_path):
        return tracks
    try:
        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_streams", "-select_streams", "a",
            video_path
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", shell=False)
        if res.returncode != 0 or not res.stdout.strip():
            return tracks
        info = json.loads(res.stdout)
        for idx, stream in enumerate(info.get("streams", [])):
            tags = stream.get("tags", {}) or {}
            title = str(tags.get("title", "") or tags.get("TITLE", "")).strip()
            lang = str(tags.get("language", "") or tags.get("LANGUAGE", "und")).strip()
            codec = str(stream.get("codec_name", "unknown")).strip()
            is_ai_dub = "ai dubbing" in title.lower() or title.lower().startswith("ai dub")
            tracks.append({
                "index": idx,
                "codec": codec,
                "language": lang,
                "title": title,
                "channels": int(stream.get("channels", 0) or 0),
                "channel_layout": str(stream.get("channel_layout", "") or "").strip(),
                "is_ai_dub": is_ai_dub
            })
    except Exception:
        pass
    return tracks

def pick_best_source_audio_track(tracks):
    """
    Selects the first non-AI-dubbing audio track index. Falls back to 0 if none found.
    """
    for t in tracks:
        if not t.get("is_ai_dub", False):
            return t["index"]
    return 0

def extract_audio_from_video(video_path, output_audio_path, audio_stream_index=None):
    if audio_stream_index is None:
        audio_stream_index = pick_best_source_audio_track(get_video_audio_tracks(video_path))
    cmd = ["ffmpeg", "-y", "-i", video_path]
    if audio_stream_index is not None:
        cmd.extend(["-map", f"0:a:{int(audio_stream_index)}"])
    cmd.extend(["-vn", "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", output_audio_path])
    run_cmd(cmd)
    return output_audio_path


def extract_center_channel_for_diarization(video_path, output_audio_path, audio_stream_index=None, log_cb=print):
    """
    Extracts the Center (FC) channel as mono PCM when the source audio track is 5.1/7.1 surround.
    Returns output_audio_path if a non-silent surround center channel was extracted, else None.
    """
    if not video_path or not os.path.exists(video_path):
        return None
    tracks = get_video_audio_tracks(video_path)
    if not tracks:
        return None
    if audio_stream_index is None:
        audio_stream_index = pick_best_source_audio_track(tracks)

    target_track = next((t for t in tracks if t["index"] == int(audio_stream_index)), None)
    if target_track is None:
        return None

    channels = int(target_track.get("channels", 0) or 0)
    layout = str(target_track.get("channel_layout", "") or "").lower()
    if channels < 6 and "5.1" not in layout and "7.1" not in layout:
        return None

    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-map", f"0:a:{int(audio_stream_index)}",
        "-vn", "-af", "pan=mono|c0=FC",
        "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE),
        output_audio_path,
    ]
    try:
        run_cmd(cmd)
        data, _ = sf.read(output_audio_path)
        if len(data.shape) > 1:
            data = np.mean(data, axis=1)
        rms = float(np.sqrt(np.mean(np.square(data.astype(np.float32))))) if len(data) > 0 else 0.0
        if rms <= 1e-4:
            if os.path.exists(output_audio_path):
                os.remove(output_audio_path)
            return None
        log_cb(f"[Audio] Surround audio detected ({channels}ch, {layout or 'surround'}). Extracted Center (FC) channel for diarization.")
        return output_audio_path
    except Exception as e:
        log_cb(f"[Audio] Center channel extraction skipped: {e}")
        if os.path.exists(output_audio_path):
            try:
                os.remove(output_audio_path)
            except Exception:
                pass
        return None


def enhance_speech_deepfilternet(input_wav, output_wav, log_cb=print):
    """
    Optionally denoises speech for diarization using DeepFilterNet3 in 60s chunks.
    Falls back gracefully to input_wav if DeepFilterNet3 is unavailable or fails.
    """
    if not input_wav or not os.path.exists(input_wav):
        return input_wav

    model = None
    df_state = None
    try:
        try:
            from modules.ai_runtime import torch
            from df.enhance import enhance, init_df
        except ImportError:
            log_cb("[DeepFilterNet3] Installing deepfilternet...")
            subprocess.check_call(
                [
                    sys.executable, "-m", "pip", "--disable-pip-version-check",
                    "install", "--retries", "1", "--timeout", "20", "--no-deps", "deepfilternet",
                ],
                shell=False,
            )
            from df.enhance import enhance, init_df

        import scipy.signal

        log_cb("[DeepFilterNet3] Loading DeepFilterNet3 speech enhancement model...")
        model, df_state, _ = init_df()
        target_sr = int(df_state.sr())

        audio_data, sr = sf.read(input_wav)
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
        audio_data = audio_data.astype(np.float32)

        if int(sr) != target_sr:
            g = math.gcd(target_sr, int(sr))
            audio_data = scipy.signal.resample_poly(audio_data, target_sr // g, int(sr) // g).astype(np.float32)

        chunk_samples = int(target_sr * 60)
        enhanced_chunks = []
        for start in range(0, len(audio_data), chunk_samples):
            chunk = audio_data[start:start + chunk_samples]
            if len(chunk) == 0:
                continue
            chunk_tensor = torch.from_numpy(chunk).unsqueeze(0)
            with torch.no_grad():
                out_tensor = enhance(model, df_state, chunk_tensor)
            enhanced_chunks.append(out_tensor.squeeze(0).cpu().numpy().astype(np.float32))
            del chunk_tensor, out_tensor

        if not enhanced_chunks:
            return input_wav

        enhanced = np.concatenate(enhanced_chunks).astype(np.float32)
        if int(sr) != target_sr:
            g = math.gcd(int(sr), target_sr)
            enhanced = scipy.signal.resample_poly(enhanced, int(sr) // g, target_sr // g).astype(np.float32)

        sf.write(output_wav, enhanced, int(sr))
        log_cb("[DeepFilterNet3] Speech enhancement complete for diarization.")
        return output_wav
    except Exception as e:
        log_cb(f"[DeepFilterNet3] Skipping enhancement ({e}). Using original speech track.")
        return input_wav
    finally:
        if model is not None:
            del model
        if df_state is not None:
            del df_state
        clear_vram()

def separate_sources(audio_path, output_dir, log_cb=print):
    """
    Separates speech dialogue from background music and sound effects using HTDemucs.
    """
    log_cb("[Separation] Running HTDemucs to isolate dialogue and preserve background...")
    clear_vram()
    cmd = [
        sys.executable, "-m", "demucs.separate",
        "-n", "htdemucs",
        "--two-stems", "vocals",
        "-j", "1",
        "-o", output_dir,
        audio_path
    ]
    run_cmd(cmd)
    
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    demucs_out = os.path.join(output_dir, "htdemucs", base_name)
    vocals_src = os.path.join(demucs_out, "vocals.wav")
    no_vocals_src = os.path.join(demucs_out, "no_vocals.wav")
    
    bgm_path = os.path.join(output_dir, "bgm.wav")
    vocals_path = os.path.join(output_dir, "vocals.wav")
    
    if os.path.exists(no_vocals_src):
        os.replace(no_vocals_src, bgm_path)
    if os.path.exists(vocals_src):
        os.replace(vocals_src, vocals_path)
        
    clear_vram()
    log_cb("[Separation] Done. Clean speech track and background audio (BGM & SFX) ready.")
    return vocals_path, bgm_path

