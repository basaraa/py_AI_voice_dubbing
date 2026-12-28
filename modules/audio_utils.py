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
        squares = 0.0
        count = 0
        with sf.SoundFile(output_audio_path) as src:
            for block in src.blocks(blocksize=65536, dtype="float32", always_2d=True):
                mono = block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]
                squares += float(np.sum(np.square(mono, dtype=np.float64)))
                count += len(mono)
        rms = float(np.sqrt(squares / count)) if count else 0.0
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


def _plan_audio_chunks(total_frames, sample_rate, chunk_seconds, overlap_seconds=0.0):
    """Build contiguous [start, end) chunk ranges, merging a tiny final tail into the previous chunk."""
    total = int(total_frames)
    if total <= 0:
        return []
    step = max(int(sample_rate), int(round(float(chunk_seconds) * sample_rate)))
    min_tail = max(int(sample_rate), int(round(float(overlap_seconds) * 2.0 * sample_rate)))
    ranges = []
    start = 0
    while start < total:
        end = min(total, start + step)
        ranges.append((start, end))
        start = end
    if len(ranges) >= 2 and (ranges[-1][1] - ranges[-1][0]) < min_tail:
        ranges[-2] = (ranges[-2][0], ranges[-1][1])
        ranges.pop()
    return ranges


def enhance_speech_deepfilternet(input_wav, output_wav, log_cb=print):
    """
    Optionally denoises speech for diarization using DeepFilterNet3 in streamed 60s chunks.
    Uses a short discarded context overlap on chunk edges to prevent resampling artifacts
    and keeps RAM usage flat regardless of video length.
    Falls back gracefully to input_wav if DeepFilterNet3 is unavailable or fails.
    """
    if not input_wav or not os.path.exists(input_wav):
        return input_wav

    model = None
    df_state = None
    tmp_out = output_wav + ".tmp"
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
            from modules.ai_runtime import torch
            from df.enhance import enhance, init_df

        import scipy.signal

        log_cb("[DeepFilterNet3] Loading DeepFilterNet3 speech enhancement model...")
        model, df_state, _ = init_df()
        target_sr = int(df_state.sr())

        with sf.SoundFile(input_wav) as src:
            in_sr = int(src.samplerate)
            total_frames = int(len(src))
            chunks = _plan_audio_chunks(total_frames, in_sr, chunk_seconds=60.0, overlap_seconds=0.25)
            if not chunks:
                return input_wav

            ctx_in = int(round(0.25 * in_sr))
            g_up = math.gcd(target_sr, in_sr)
            up_to_target, down_to_target = target_sr // g_up, in_sr // g_up
            g_back = math.gcd(in_sr, target_sr)
            up_to_in, down_to_in = in_sr // g_back, target_sr // g_back

            with sf.SoundFile(tmp_out, mode="w", samplerate=in_sr, channels=1,
                              format="WAV", subtype="PCM_16") as dst:
                for in_start, in_end in chunks:
                    read_start = max(0, in_start - ctx_in)
                    read_end = min(total_frames, in_end + ctx_in)
                    left_pad = in_start - read_start
                    core_len = in_end - in_start

                    src.seek(read_start)
                    chunk = src.read(read_end - read_start, dtype="float32", always_2d=True)
                    chunk = chunk.mean(axis=1) if chunk.shape[1] > 1 else chunk[:, 0]
                    if len(chunk) == 0:
                        continue

                    if in_sr != target_sr:
                        chunk_df = scipy.signal.resample_poly(chunk, up_to_target, down_to_target).astype(np.float32)
                    else:
                        chunk_df = chunk

                    chunk_tensor = torch.from_numpy(chunk_df).unsqueeze(0)
                    with torch.no_grad():
                        out_tensor = enhance(model, df_state, chunk_tensor)
                    enhanced_chunk = out_tensor.squeeze(0).cpu().numpy().astype(np.float32)
                    del chunk_tensor, out_tensor, chunk_df, chunk

                    if in_sr != target_sr:
                        enhanced_chunk = scipy.signal.resample_poly(
                            enhanced_chunk, up_to_in, down_to_in
                        ).astype(np.float32)

                    core = enhanced_chunk[left_pad : left_pad + core_len]
                    if len(core) < core_len:
                        core = np.pad(core, (0, core_len - len(core)), mode="constant")
                    np.clip(core, -1.0, 1.0, out=core)
                    dst.write(core)
                    del enhanced_chunk, core

        os.replace(tmp_out, output_wav)
        log_cb("[DeepFilterNet3] Speech enhancement complete for diarization.")
        return output_wav
    except Exception as e:
        log_cb(f"[DeepFilterNet3] Skipping enhancement ({e}). Using original speech track.")
        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except OSError:
                pass
        return input_wav
    finally:
        if model is not None:
            del model
        if df_state is not None:
            del df_state
        clear_vram()


def _cleanup_empty_demucs_dir(output_dir):
    """Remove empty leftover htdemucs subdirectories created by older Demucs runs."""
    demucs_root = Path(output_dir).resolve() / "htdemucs"
    if not demucs_root.is_dir():
        return
    for entry in list(demucs_root.iterdir()):
        if entry.is_dir():
            try:
                entry.rmdir()
            except OSError:
                pass
    try:
        demucs_root.rmdir()
    except OSError:
        pass


def separate_sources_chunked(
    audio_path,
    output_dir,
    log_cb=print,
    chunk_seconds=300.0,
    overlap_seconds=0.5,
    context_seconds=4.0,
    separator=None,
):
    """
    Separates speech dialogue from background audio using HTDemucs in streamed chunks.
    Keeps the Separator model loaded once, processes fixed-size windows with discarded
    context padding plus a linear crossfade seam, avoids per-chunk rescaling, and writes
    vocals.wav and bgm.wav incrementally to keep RAM usage flat on very long videos.
    """
    from modules.ai_runtime import DEVICE, torch
    from demucs.audio import convert_audio

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    vocals_path = out_dir / "vocals.wav"
    bgm_path = out_dir / "bgm.wav"
    vocals_tmp = out_dir / "vocals.wav.tmp"
    bgm_tmp = out_dir / "bgm.wav.tmp"

    owns_separator = separator is None
    log_cb("[Separation] Running HTDemucs (chunked streaming) to isolate dialogue and preserve background...")
    clear_vram()

    try:
        if owns_separator:
            from demucs.api import Separator
            separator = Separator(
                model="htdemucs",
                device=DEVICE,
                shifts=1,
                split=True,
                overlap=0.25,
                jobs=1,
            )

        target_sr = int(separator.samplerate)
        target_ch = int(separator.audio_channels)

        with sf.SoundFile(audio_path) as src:
            in_sr = int(src.samplerate)
            total_frames = int(len(src))
            if total_frames <= 0:
                raise ValueError("Input audio for HTDemucs separation is empty.")

            out_total = int(round(total_frames * target_sr / in_sr))
            xfade_in = int(round(float(overlap_seconds) * in_sr))
            xfade_out = int(round(float(overlap_seconds) * target_sr))
            ctx_in = int(round(float(context_seconds) * in_sr))
            chunks = _plan_audio_chunks(total_frames, in_sr, chunk_seconds, overlap_seconds)

            prev_voc_tail = None
            prev_bgm_tail = None
            prev_xfade = 0
            total_chunks = len(chunks)

            with (
                sf.SoundFile(str(vocals_tmp), mode="w", samplerate=target_sr, channels=target_ch,
                             format="WAV", subtype="PCM_16") as voc_dst,
                sf.SoundFile(str(bgm_tmp), mode="w", samplerate=target_sr, channels=target_ch,
                             format="WAV", subtype="PCM_16") as bgm_dst,
            ):
                for idx, (in_core_start, in_core_end) in enumerate(chunks):
                    is_last = idx == total_chunks - 1
                    out_core_start = int(round(in_core_start * target_sr / in_sr))
                    out_core_end = out_total if is_last else int(round(in_core_end * target_sr / in_sr))
                    in_seg_end = in_core_end if is_last else min(total_frames, in_core_end + xfade_in)
                    out_seg_end = out_total if is_last else min(out_total, out_core_end + xfade_out)
                    core_out_len = out_core_end - out_core_start
                    seg_out_len = out_seg_end - out_core_start
                    actual_xfade = 0 if is_last else (out_seg_end - out_core_end)

                    read_start = max(0, in_core_start - ctx_in)
                    read_end = min(total_frames, in_seg_end + ctx_in)
                    left_trim = out_core_start - int(round(read_start * target_sr / in_sr))

                    if total_chunks > 1:
                        log_cb(f"[Separation] Processing chunk {idx + 1}/{total_chunks}...")

                    src.seek(read_start)
                    raw_np = src.read(read_end - read_start, dtype="float32", always_2d=True)
                    wav_t = torch.from_numpy(raw_np.T.copy())
                    del raw_np
                    wav_t = convert_audio(wav_t, in_sr, target_sr, target_ch)

                    with torch.inference_mode():
                        _, stems = separator.separate_tensor(wav_t, target_sr)
                    del wav_t

                    vocals_t = stems.pop("vocals")
                    bgm_t = None
                    for other_t in stems.values():
                        bgm_t = other_t.clone() if bgm_t is None else (bgm_t + other_t)
                    if bgm_t is None:
                        bgm_t = torch.zeros_like(vocals_t)
                    del stems

                    voc_np = vocals_t.detach().cpu().numpy().astype(np.float32, copy=False)
                    bgm_np = bgm_t.detach().cpu().numpy().astype(np.float32, copy=False)
                    del vocals_t, bgm_t

                    voc_seg = voc_np[:, left_trim : left_trim + seg_out_len]
                    bgm_seg = bgm_np[:, left_trim : left_trim + seg_out_len]
                    if voc_seg.shape[1] < seg_out_len:
                        pad_w = seg_out_len - voc_seg.shape[1]
                        voc_seg = np.pad(voc_seg, ((0, 0), (0, pad_w)), mode="constant")
                        bgm_seg = np.pad(bgm_seg, ((0, 0), (0, pad_w)), mode="constant")
                    del voc_np, bgm_np

                    if prev_xfade > 0 and prev_voc_tail is not None:
                        fade = np.linspace(0.0, 1.0, prev_xfade, dtype=np.float32)[None, :]
                        voc_head = prev_voc_tail * (1.0 - fade) + voc_seg[:, :prev_xfade] * fade
                        bgm_head = prev_bgm_tail * (1.0 - fade) + bgm_seg[:, :prev_xfade] * fade
                        np.clip(voc_head, -1.0, 1.0, out=voc_head)
                        np.clip(bgm_head, -1.0, 1.0, out=bgm_head)
                        voc_dst.write(voc_head.T)
                        bgm_dst.write(bgm_head.T)
                        del voc_head, bgm_head, fade

                    mid_voc = voc_seg[:, prev_xfade:core_out_len]
                    mid_bgm = bgm_seg[:, prev_xfade:core_out_len]
                    if mid_voc.shape[1] > 0:
                        np.clip(mid_voc, -1.0, 1.0, out=mid_voc)
                        np.clip(mid_bgm, -1.0, 1.0, out=mid_bgm)
                        voc_dst.write(mid_voc.T)
                        bgm_dst.write(mid_bgm.T)

                    if not is_last and actual_xfade > 0:
                        prev_voc_tail = voc_seg[:, core_out_len : core_out_len + actual_xfade].copy()
                        prev_bgm_tail = bgm_seg[:, core_out_len : core_out_len + actual_xfade].copy()
                        prev_xfade = actual_xfade
                    else:
                        prev_voc_tail = None
                        prev_bgm_tail = None
                        prev_xfade = 0

                    del voc_seg, bgm_seg, mid_voc, mid_bgm
                    clear_vram()

        os.replace(vocals_tmp, vocals_path)
        os.replace(bgm_tmp, bgm_path)
        _cleanup_empty_demucs_dir(out_dir)
        log_cb("[Separation] Done. Clean speech track and background audio (BGM & SFX) ready.")
        return str(vocals_path), str(bgm_path)
    except Exception:
        for tmp_file in (vocals_tmp, bgm_tmp):
            if tmp_file.exists():
                try:
                    tmp_file.unlink()
                except OSError:
                    pass
        raise
    finally:
        if owns_separator and separator is not None:
            del separator
        clear_vram()


def separate_sources(audio_path, output_dir, log_cb=print):
    """
    Separates speech dialogue from background music and sound effects using HTDemucs.
    Runs inside a short-lived AI worker subprocess when called from the GUI so all RAM/VRAM
    is returned to the OS immediately after separation completes.
    """
    if os.environ.get("DUBBING_AI_WORKER") != "1":
        from modules.ai_worker import run_job
        vocals_path, bgm_path = run_job("separate", log_cb, audio_path=audio_path, output_dir=output_dir)
        return vocals_path, bgm_path
    return separate_sources_chunked(audio_path, output_dir, log_cb=log_cb)

