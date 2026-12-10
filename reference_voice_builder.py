"""
Standalone Reference Voice Builder (Procedural Tkinter Tool)
------------------------------------------------------------
Scans ./voices_creation/ for short character voice clips (<name>_<number>.mp3/.wav),
analyzes loudness, clipping, silence ratio, and spectral balance, selects the most
consistent clips, normalizes and stitches them into a clean 6-9.5s 24kHz mono WAV
suitable for Higgs TTS 3, Chatterbox, and XTTS-v2 zero-shot voice cloning.
"""

from importlib.metadata import PackageNotFoundError, distribution
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk


def ensure_dependencies():
    """Checks required runtime packages and installs any missing ones."""
    for pkg in ("numpy", "soundfile", "sounddevice"):
        try:
            distribution(pkg)
        except PackageNotFoundError:
            print(f"[Setup] Installing {pkg}...", flush=True)
            subprocess.check_call(
                [sys.executable, "-m", "pip", "--disable-pip-version-check", "install", pkg],
                shell=False,
            )


ensure_dependencies()

import numpy as np
import sounddevice as sd
import soundfile as sf


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.join(SCRIPT_DIR, "voices_creation")
VOICES_DIR = os.path.join(SCRIPT_DIR, "voices")
SUPPORTED_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
TARGET_SR = 24000
TARGET_RMS = 0.125  # ~ -18 dBFS balanced speech level
GAP_SECONDS = 0.28
FADE_SECONDS = 0.015


def validate_safe_path(target_path, allowed_dir):
    """Ensures target_path resolves strictly inside allowed_dir."""
    real_base = os.path.realpath(allowed_dir)
    real_target = os.path.realpath(target_path)
    if os.path.commonpath([real_base, real_target]) != real_base:
        raise ValueError(f"Unsafe path outside allowed directory: {target_path}")
    return real_target


def run_ffmpeg_decode(input_path, output_wav_path):
    """Decodes an audio file to 24 kHz mono PCM WAV using ffmpeg without shell."""
    startupinfo = None
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-af", "highpass=f=70",
        "-ar", str(TARGET_SR), "-ac", "1", "-c:a", "pcm_s16le",
        output_wav_path,
    ]
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, startupinfo=startupinfo, shell=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed for {os.path.basename(input_path)}: {proc.stderr[-300:]}")


def run_ffmpeg_encode_mp3(input_wav_path, output_mp3_path):
    """Encodes a WAV file to high-quality 192 kbps mono MP3 without shell."""
    startupinfo = None
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    cmd = [
        "ffmpeg", "-y", "-i", input_wav_path,
        "-ar", str(TARGET_SR), "-ac", "1", "-b:a", "192k",
        output_mp3_path,
    ]
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, startupinfo=startupinfo, shell=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg MP3 encode failed: {proc.stderr[-300:]}")


def extract_group_name(filepath):
    """Extracts shared character group name from '<name>_<number>.<ext>'."""
    stem = os.path.splitext(os.path.basename(filepath))[0].strip()
    grouped = re.sub(r"(?:[_\-\s]+|\s*\()\d+\)?$", "", stem).strip()
    return grouped or stem


def scan_source_clips(directory, recursive=False):
    """Scans directory for supported audio clips and groups them by common name."""
    os.makedirs(directory, exist_ok=True)
    found = []
    if recursive:
        for root_dir, _, files in os.walk(directory):
            for fname in sorted(files):
                if fname.lower().endswith(SUPPORTED_EXTS):
                    found.append(os.path.join(root_dir, fname))
    else:
        for fname in sorted(os.listdir(directory)):
            full = os.path.join(directory, fname)
            if os.path.isfile(full) and fname.lower().endswith(SUPPORTED_EXTS):
                found.append(full)

    groups = {}
    for path in found:
        gname = extract_group_name(path)
        groups.setdefault(gname, []).append(path)
    return groups


def trim_silence_bounds(samples, sr, db_thresh=34.0, pad_sec=0.03):
    """Trims leading and trailing silence while preserving short natural padding."""
    if len(samples) == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if peak <= 1e-6:
        return np.zeros(0, dtype=np.float32)

    thresh = max(peak * (10.0 ** (-db_thresh / 20.0)), 0.005)
    win = max(1, int(sr * 0.01))
    num_frames = len(samples) // win
    if num_frames == 0:
        return samples

    framed = samples[: num_frames * win].reshape(num_frames, win)
    frame_rms = np.sqrt(np.mean(framed * framed, axis=1))
    active = np.where(frame_rms >= thresh)[0]
    if len(active) == 0:
        return np.zeros(0, dtype=np.float32)

    pad = int(sr * pad_sec)
    start_idx = max(0, int(active[0]) * win - pad)
    end_idx = min(len(samples), int(active[-1] + 1) * win + pad)
    return samples[start_idx:end_idx].astype(np.float32)


def trim_long_clip_at_pause(samples, sr, target_dur=8.5, max_dur=9.85):
    """Trims clips longer than max_dur at a real inter-phrase pause (>=180ms, fallback >=100ms)."""
    max_samples = min(len(samples), int(sr * max_dur))
    if len(samples) <= int(sr * max_dur):
        return samples, False

    min_sec = 4.0
    search_end_sec = min(max_dur, max(target_dur + 0.85, 9.85))
    min_search = int(sr * min_sec)
    search_end = int(sr * search_end_sec)
    win = max(1, int(sr * 0.02))  # 20ms resolution to distinguish real gaps from consonant stops

    if search_end > min_search + win * 5:
        region = samples[min_search:search_end]
        n_frames = len(region) // win
        if n_frames > 0:
            framed = region[: n_frames * win].reshape(n_frames, win)
            frame_rms = np.sqrt(np.mean(framed * framed, axis=1))
            peak = float(np.max(np.abs(samples)))
            pause_thresh = max(peak * 0.045, 0.012)
            is_quiet = frame_rms <= pause_thresh

            # Find contiguous quiet runs (start_frame, length_frames).
            runs = []
            run_start = None
            for i, q in enumerate(is_quiet):
                if q and run_start is None:
                    run_start = i
                elif not q and run_start is not None:
                    runs.append((run_start, i - run_start))
                    run_start = None
            if run_start is not None:
                runs.append((run_start, len(is_quiet) - run_start))

            # Prefer real pauses >= 180ms (9 frames), fallback >= 100ms (5 frames).
            candidates = [r for r in runs if r[1] >= 9] or [r for r in runs if r[1] >= 5]
            if candidates:
                best = min(
                    candidates,
                    key=lambda r: abs((min_sec + (r[0] + r[1] * 0.5) * 0.02) - target_dur) - min(r[1], 25) * 0.03,
                )
                mid_frame = best[0] + best[1] // 2
                cut_idx = min_search + mid_frame * win
                trimmed = samples[:cut_idx].astype(np.float32)
                return trim_silence_bounds(trimmed, sr), True

    cut = samples[:max_samples].astype(np.float32)
    fade = min(len(cut), int(sr * 0.10))
    if fade > 0:
        cut[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return cut, True


def analyze_clip(filepath, target_duration=8.5):
    """Decodes and scores a single audio clip for zero-shot reference suitability."""
    safe_path = validate_safe_path(filepath, SOURCE_DIR)
    fd, tmp_wav = tempfile.mkstemp(prefix="ref_analyze_", suffix=".wav")
    os.close(fd)
    try:
        run_ffmpeg_decode(safe_path, tmp_wav)
        data, sr = sf.read(tmp_wav, dtype="float32")
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass

    if data.ndim > 1:
        data = np.mean(data, axis=1)

    trimmed = trim_silence_bounds(data, sr)
    trimmed, was_auto_trimmed = trim_long_clip_at_pause(trimmed, sr, target_dur=target_duration, max_dur=9.85)
    dur = len(trimmed) / float(sr) if sr > 0 else 0.0
    if dur < 0.6:
        return {
            "path": safe_path,
            "filename": os.path.basename(safe_path),
            "duration": dur,
            "rms": 0.0,
            "rms_db": -99.0,
            "peak": 0.0,
            "crest": 0.0,
            "speech_ratio": 0.0,
            "centroid_hz": 0.0,
            "usable": False,
            "reason": "Too short (<0.6s)",
            "score": 0.0,
            "selected": False,
        }

    peak = float(np.max(np.abs(trimmed)))
    clipped_ratio = float(np.mean(np.abs(trimmed) >= 0.985))

    win = max(1, int(sr * 0.02))
    n_frames = len(trimmed) // win
    framed = trimmed[: n_frames * win].reshape(n_frames, win)
    frame_rms = np.sqrt(np.mean(framed * framed, axis=1))
    speech_thresh = max(peak * 0.04, 0.008)
    active_frames = frame_rms[frame_rms >= speech_thresh]
    speech_ratio = float(len(active_frames) / max(1, n_frames))
    active_rms = float(np.sqrt(np.mean(active_frames * active_frames))) if len(active_frames) > 0 else 0.0
    rms_db = float(20.0 * np.log10(max(active_rms, 1e-6)))
    crest = float(peak / max(active_rms, 1e-6))

    # Spectral centroid (80-8000 Hz) to measure tonal consistency across clips.
    spectrum = np.abs(np.fft.rfft(trimmed))
    freqs = np.fft.rfftfreq(len(trimmed), d=1.0 / sr)
    band = (freqs >= 80.0) & (freqs <= 8000.0)
    band_mag = spectrum[band]
    mag_sum = float(np.sum(band_mag))
    centroid_hz = float(np.sum(freqs[band] * band_mag) / mag_sum) if mag_sum > 1e-8 else 0.0

    reason = "OK (auto-trimmed)" if was_auto_trimmed else "OK"
    usable = True
    if active_rms < 0.012:
        usable, reason = False, "Too quiet"
    elif clipped_ratio > 0.015:
        usable, reason = False, "Clipped/distorted"
    elif speech_ratio < 0.35:
        usable, reason = False, "Too much silence"
    elif crest < 1.6 or crest > 12.0:
        usable, reason = False, f"Bad dynamics (crest {crest:.1f})"

    return {
        "path": safe_path,
        "filename": os.path.basename(safe_path),
        "duration": dur,
        "rms": active_rms,
        "rms_db": rms_db,
        "peak": peak,
        "crest": crest,
        "speech_ratio": speech_ratio,
        "centroid_hz": centroid_hz,
        "usable": usable,
        "reason": reason,
        "score": 0.0,
        "selected": False,
    }


def score_and_select_clips(clips, target_duration=8.5, max_duration=9.95):
    """Scores usable clips by acoustic consistency and selects an optimal subset <= 9.5s."""
    usable = [c for c in clips if c["usable"]]
    for c in clips:
        c["selected"] = False
        c["score"] = 0.0

    if not usable:
        return []

    med_rms = float(np.median([c["rms"] for c in usable]))
    med_centroid = float(np.median([c["centroid_hz"] for c in usable]))

    for c in usable:
        rms_ratio = max(c["rms"], 1e-6) / max(med_rms, 1e-6)
        rms_penalty = abs(np.log2(rms_ratio)) * 18.0
        cent_diff = abs(c["centroid_hz"] - med_centroid) / max(med_centroid, 300.0)
        cent_penalty = cent_diff * 25.0
        dur_bonus = 15.0 if 1.2 <= c["duration"] <= 5.5 else 6.0
        crest_bonus = 10.0 if 3.0 <= c["crest"] <= 8.5 else 3.0
        c["score"] = max(1.0, 50.0 + c["speech_ratio"] * 25.0 + dur_bonus + crest_bonus - rms_penalty - cent_penalty)

    ranked = sorted(usable, key=lambda item: item["score"], reverse=True)
    selected = []
    total_dur = 0.1  # 0.05s leading + 0.05s trailing padding

    for c in ranked:
        gap = GAP_SECONDS if selected else 0.0
        projected = total_dur + gap + c["duration"]
        if projected <= max_duration:
            # Avoid mixing clips with wildly different raw loudness (> 2.3x).
            if selected:
                rms_vals = [x["rms"] for x in selected] + [c["rms"]]
                if max(rms_vals) / max(min(rms_vals), 1e-6) > 2.3 and total_dur >= 5.5:
                    continue
            c["selected"] = True
            selected.append(c)
            total_dur = projected
            if total_dur >= target_duration:
                break

    if not selected and ranked:
        ranked[0]["selected"] = True
        selected.append(ranked[0])

    return selected


def normalize_and_stitch(selected_clips, output_path, target_duration=8.5, allowed_out_dir=SCRIPT_DIR):
    """Normalizes loudness, applies smooth edge fades, and exports stitched MP3/WAV."""
    if not selected_clips:
        raise ValueError("No usable clips selected to stitch.")

    fade_samples = int(TARGET_SR * FADE_SECONDS)
    gap_silence = np.zeros(int(TARGET_SR * GAP_SECONDS), dtype=np.float32)
    edge_pad = np.zeros(int(TARGET_SR * 0.05), dtype=np.float32)
    parts = [edge_pad]

    for idx, clip in enumerate(selected_clips):
        safe_path = validate_safe_path(clip["path"], SOURCE_DIR)
        fd, tmp_wav = tempfile.mkstemp(prefix="ref_stitch_", suffix=".wav")
        os.close(fd)
        try:
            run_ffmpeg_decode(safe_path, tmp_wav)
            data, sr = sf.read(tmp_wav, dtype="float32")
        finally:
            if os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except OSError:
                    pass

        if data.ndim > 1:
            data = np.mean(data, axis=1)
        trimmed = trim_silence_bounds(data, sr)
        trimmed, _ = trim_long_clip_at_pause(trimmed, sr, target_dur=target_duration, max_dur=9.85)
        if len(trimmed) == 0:
            continue

        # Normalize active speech RMS to TARGET_RMS with soft peak protection.
        gain = TARGET_RMS / max(clip["rms"], 1e-6)
        gain = min(gain, 0.92 / max(float(np.max(np.abs(trimmed))), 1e-6))
        normed = (trimmed * gain).astype(np.float32)

        if len(normed) > fade_samples * 2:
            ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
            normed[:fade_samples] *= ramp
            normed[-fade_samples:] *= ramp[::-1]

        if idx > 0:
            parts.append(gap_silence)
        parts.append(normed)

    parts.append(edge_pad)
    combined = np.concatenate(parts)
    safe_out = validate_safe_path(output_path, allowed_out_dir)
    if safe_out.lower().endswith(".mp3"):
        fd_m, master_wav = tempfile.mkstemp(prefix="ref_master_", suffix=".wav")
        os.close(fd_m)
        try:
            sf.write(master_wav, combined, TARGET_SR, subtype="PCM_16")
            run_ffmpeg_encode_mp3(master_wav, safe_out)
        finally:
            if os.path.exists(master_wav):
                try:
                    os.remove(master_wav)
                except OSError:
                    pass
    else:
        sf.write(safe_out, combined, TARGET_SR, subtype="PCM_16")
    return len(combined) / float(TARGET_SR)


def transcribe_reference_whisper(wav_path, log_cb=print):
    """Generates a companion .txt transcript for the built reference WAV using Whisper."""
    try:
        import torch
        from faster_whisper import WhisperModel
    except ImportError:
        log_cb("[Whisper] faster-whisper not installed; skipping .txt transcription.")
        return ""

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute = "float16" if device == "cuda" else "int8"
    log_cb(f"[Whisper] Transcribing {os.path.basename(wav_path)}...")
    model = WhisperModel("medium", device=device, compute_type=compute)
    try:
        segments, _ = model.transcribe(wav_path, vad_filter=True)
        text = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    if text:
        txt_path = os.path.splitext(wav_path)[0] + ".txt"
        with open(txt_path, "w", encoding="utf-8") as handle:
            handle.write(text)
        log_cb(f"[Whisper] Saved transcript: {os.path.basename(txt_path)}")
    return text


def create_builder_app():
    """Creates the procedural Tkinter GUI for Reference Voice Builder."""
    root = tk.Tk()
    root.title("Zero-Shot Reference Voice Builder")
    root.geometry("1120x740")
    root.minsize(900, 600)

    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure("Treeview", rowheight=23)
    style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"))

    state = {
        "groups": {},
        "active_group": None,
        "last_built_wav": "",
        "busy": False,
    }

    # --- Top Controls ---
    top = ttk.LabelFrame(root, text=" Source & Assembly Settings (voices_creation/) ", padding=8)
    top.pack(fill="x", padx=10, pady=(8, 4))

    row1 = ttk.Frame(top)
    row1.pack(fill="x", pady=2)

    recursive_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(row1, text="Recursive Scan", variable=recursive_var).pack(side="left", padx=(0, 12))

    ttk.Label(row1, text="Target Duration (s):").pack(side="left", padx=(0, 4))
    target_dur_var = tk.StringVar(value="8.5")
    ttk.Spinbox(row1, from_=4.0, to=9.5, increment=0.5, width=5, textvariable=target_dur_var).pack(side="left", padx=(0, 14))

    transcribe_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(row1, text="Auto-transcribe (.txt) with Whisper", variable=transcribe_var).pack(side="left", padx=(0, 12))

    copy_voices_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(row1, text="Save to ./voices/ (instead of root)", variable=copy_voices_var).pack(side="left", padx=(0, 12))

    ttk.Button(row1, text="📁 Open voices_creation/", command=lambda: os.startfile(SOURCE_DIR) if os.name == "nt" else subprocess.run(["xdg-open", SOURCE_DIR], shell=False)).pack(side="right", padx=3)
    rescan_btn = ttk.Button(row1, text="🔄 Rescan & Analyze")
    rescan_btn.pack(side="right", padx=3)

    # --- Middle Paned Tables ---
    paned = ttk.PanedWindow(root, orient="vertical")
    paned.pack(fill="both", expand=True, padx=10, pady=4)

    grp_frame = ttk.LabelFrame(paned, text=" 1. Character Voice Groups ", padding=5)
    paned.add(grp_frame, weight=2)

    grp_toolbar = ttk.Frame(grp_frame)
    grp_toolbar.pack(fill="x", pady=(0, 4))
    build_sel_btn = ttk.Button(grp_toolbar, text="🔨 Build Selected Group(s)", style="Accent.TButton")
    build_sel_btn.pack(side="left", padx=3)
    build_all_btn = ttk.Button(grp_toolbar, text="⚡ Build All Usable Groups")
    build_all_btn.pack(side="left", padx=3)
    play_built_btn = ttk.Button(grp_toolbar, text="▶ Play Last Built MP3", state="disabled")
    play_built_btn.pack(side="left", padx=8)
    ttk.Button(grp_toolbar, text="⏹ Stop Audio", command=lambda: sd.stop()).pack(side="left", padx=3)

    grp_cols = ("group", "total", "usable", "selected", "est_dur", "status")
    grp_tree = ttk.Treeview(grp_frame, columns=grp_cols, show="headings", height=6, selectmode="extended")
    for col, title, w in (
        ("group", "Character Group", 240),
        ("total", "Clips", 70),
        ("usable", "Usable", 70),
        ("selected", "Picked", 70),
        ("est_dur", "Est. Duration", 100),
        ("status", "Status", 360),
    ):
        grp_tree.heading(col, text=title)
        grp_tree.column(col, width=w, anchor="w" if col in ("group", "status") else "center")
    grp_tree.pack(fill="both", expand=True)

    clip_frame = ttk.LabelFrame(paned, text=" 2. Clips in Selected Group (Double-click to toggle Picked) ", padding=5)
    paned.add(clip_frame, weight=3)

    clip_toolbar = ttk.Frame(clip_frame)
    clip_toolbar.pack(fill="x", pady=(0, 4))
    ttk.Button(clip_toolbar, text="✓ Toggle Picked", command=lambda: toggle_selected_clips()).pack(side="left", padx=3)
    ttk.Button(clip_toolbar, text="▶ Play Selected Clip", command=lambda: play_selected_clip()).pack(side="left", padx=3)

    clip_cols = ("picked", "filename", "duration", "rms_db", "crest", "score", "reason")
    clip_tree = ttk.Treeview(clip_frame, columns=clip_cols, show="headings", height=8, selectmode="extended")
    for col, title, w in (
        ("picked", "Picked", 65),
        ("filename", "Filename", 320),
        ("duration", "Dur (s)", 75),
        ("rms_db", "RMS (dB)", 80),
        ("crest", "Crest", 70),
        ("score", "Score", 70),
        ("reason", "Analysis", 240),
    ):
        clip_tree.heading(col, text=title)
        clip_tree.column(col, width=w, anchor="w" if col in ("filename", "reason") else "center")
    clip_tree.pack(fill="both", expand=True)

    # --- Bottom Log & Progress ---
    bot = ttk.Frame(root, padding=(10, 2, 10, 8))
    bot.pack(fill="x")
    prog_var = ttk.Progressbar(bot, mode="determinate", maximum=100)
    prog_var.pack(fill="x", pady=(0, 4))
    log_box = tk.Text(bot, height=7, state="disabled", font=("Consolas", 9), wrap="word")
    log_box.pack(fill="x")

    def log(msg):
        def _append():
            log_box.config(state="normal")
            log_box.insert(tk.END, msg + "\n")
            log_box.see(tk.END)
            log_box.config(state="disabled")
        root.after(0, _append)

    def get_target_dur():
        try:
            return max(4.0, min(9.5, float(target_dur_var.get())))
        except ValueError:
            return 8.5

    def refresh_group_tree():
        for row in grp_tree.get_children():
            grp_tree.delete(row)
        for gname, gdata in state["groups"].items():
            clips = gdata["clips"]
            usable_cnt = sum(1 for c in clips if c["usable"])
            picked = [c for c in clips if c["selected"]]
            est = 0.0
            if picked:
                est = 0.2 + sum(c["duration"] for c in picked) + GAP_SECONDS * max(0, len(picked) - 1)
            grp_tree.insert(
                "", tk.END, iid=gname,
                values=(gname, len(clips), usable_cnt, len(picked), f"{est:.2f}s" if est else "-", gdata["status"]),
            )

    def refresh_clip_tree(gname):
        for row in clip_tree.get_children():
            clip_tree.delete(row)
        gdata = state["groups"].get(gname)
        if not gdata:
            return
        for idx, c in enumerate(gdata["clips"]):
            clip_tree.insert(
                "", tk.END, iid=str(idx),
                values=(
                    "☑ Yes" if c["selected"] else "☐ No",
                    c["filename"],
                    f"{c['duration']:.2f}",
                    f"{c['rms_db']:.1f}",
                    f"{c['crest']:.1f}",
                    f"{c['score']:.1f}" if c["usable"] else "-",
                    c["reason"],
                ),
            )

    def on_group_select(event=None):
        sel = grp_tree.selection()
        if sel:
            state["active_group"] = sel[0]
            refresh_clip_tree(sel[0])

    grp_tree.bind("<<TreeviewSelect>>", on_group_select)

    def toggle_selected_clips(event=None):
        gname = state["active_group"]
        if not gname or gname not in state["groups"]:
            return
        clips = state["groups"][gname]["clips"]
        for iid in clip_tree.selection():
            idx = int(iid)
            if 0 <= idx < len(clips) and clips[idx]["usable"]:
                clips[idx]["selected"] = not clips[idx]["selected"]
        refresh_group_tree()
        refresh_clip_tree(gname)

    clip_tree.bind("<Double-1>", toggle_selected_clips)

    def play_selected_clip():
        gname = state["active_group"]
        sel = clip_tree.selection()
        if not gname or not sel:
            return
        clip = state["groups"][gname]["clips"][int(sel[0])]
        fd, tmp_wav = tempfile.mkstemp(prefix="ref_play_", suffix=".wav")
        os.close(fd)
        try:
            run_ffmpeg_decode(clip["path"], tmp_wav)
            data, sr = sf.read(tmp_wav, dtype="float32")
            sd.stop()
            sd.play(data, sr)
        finally:
            if os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except OSError:
                    pass

    def play_last_built():
        if state["last_built_wav"] and os.path.isfile(state["last_built_wav"]):
            data, sr = sf.read(state["last_built_wav"], dtype="float32")
            sd.stop()
            sd.play(data, sr)

    play_built_btn.config(command=play_last_built)

    def set_busy(flag):
        state["busy"] = flag
        btn_state = "disabled" if flag else "normal"
        rescan_btn.config(state=btn_state)
        build_sel_btn.config(state=btn_state)
        build_all_btn.config(state=btn_state)

    def start_scan():
        if state["busy"]:
            return
        set_busy(True)
        prog_var.config(value=0)
        rec = recursive_var.get()
        target_dur = get_target_dur()

        def worker():
            try:
                raw_groups = scan_source_clips(SOURCE_DIR, recursive=rec)
                total_files = sum(len(v) for v in raw_groups.values())
                log(f"[Scan] Found {total_files} clip(s) across {len(raw_groups)} group(s) in voices_creation/.")
                analyzed = {}
                done = 0
                for gname, paths in raw_groups.items():
                    clips = []
                    for p in paths:
                        clips.append(analyze_clip(p, target_duration=target_dur))
                        done += 1
                        if total_files:
                            pct = int((done / total_files) * 100)
                            root.after(0, lambda v=pct: prog_var.config(value=v))
                    picked = score_and_select_clips(clips, target_duration=target_dur)
                    status = "Ready" if picked else "No usable clips"
                    analyzed[gname] = {"clips": clips, "status": status}

                def _finish():
                    state["groups"] = analyzed
                    refresh_group_tree()
                    if analyzed:
                        first = next(iter(analyzed))
                        grp_tree.selection_set(first)
                        state["active_group"] = first
                        refresh_clip_tree(first)
                    else:
                        refresh_clip_tree(None)
                    set_busy(False)
                    prog_var.config(value=100)

                root.after(0, _finish)
            except Exception as exc:
                log(f"[Error] Scan failed: {exc}")
                root.after(0, lambda: set_busy(False))

        threading.Thread(target=worker, daemon=True).start()

    def build_groups(group_names):
        if state["busy"] or not group_names:
            return
        set_busy(True)
        prog_var.config(value=0)
        do_transcribe = transcribe_var.get()
        do_copy = copy_voices_var.get()
        target_dur = get_target_dur()

        def worker():
            try:
                total = len(group_names)
                for idx, gname in enumerate(group_names):
                    gdata = state["groups"].get(gname)
                    if not gdata:
                        continue
                    picked = [c for c in gdata["clips"] if c["selected"]]
                    if not picked:
                        gdata["status"] = "Skipped (no clips picked)"
                        continue

                    safe_base = re.sub(r"[^\w\-]+", "_", gname).strip("_") or "voice"
                    out_dir = VOICES_DIR if do_copy else SCRIPT_DIR
                    os.makedirs(out_dir, exist_ok=True)
                    out_mp3 = os.path.join(out_dir, f"{safe_base}.mp3")
                    dur = normalize_and_stitch(picked, out_mp3, target_duration=target_dur, allowed_out_dir=out_dir)
                    state["last_built_wav"] = out_mp3
                    dest_label = "./voices/" if do_copy else "root"
                    log(f"[Built] {dest_label}{os.path.basename(out_mp3)} ({dur:.2f}s from {len(picked)} clips)")

                    if do_transcribe:
                        transcribe_reference_whisper(out_mp3, log_cb=log)

                    gdata["status"] = f"Saved to {dest_label}: {os.path.basename(out_mp3)} ({dur:.2f}s)"
                    pct = int(((idx + 1) / total) * 100)
                    root.after(0, lambda v=pct: prog_var.config(value=v))

                def _done():
                    refresh_group_tree()
                    if state["last_built_wav"]:
                        play_built_btn.config(state="normal")
                    set_busy(False)

                root.after(0, _done)
            except Exception as exc:
                log(f"[Error] Build failed: {exc}")
                root.after(0, lambda: [set_busy(False), messagebox.showerror("Build Error", str(exc))])

        threading.Thread(target=worker, daemon=True).start()

    rescan_btn.config(command=start_scan)
    build_sel_btn.config(command=lambda: build_groups(list(grp_tree.selection())))
    build_all_btn.config(command=lambda: build_groups(list(state["groups"].keys())))

    root.after_idle(start_scan)
    return root


if __name__ == "__main__":
    app = create_builder_app()
    app.mainloop()
