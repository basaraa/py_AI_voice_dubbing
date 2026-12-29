"""
Tab 1: Video Dubbing Studio Component (Supertonic, Edge and Clone)
---------------------------------------------------------------
Procedural component for Tab 1:
- Video and subtitle input and configuration
- Character diarization with pitch profiling and voice assignment
- Subtitle table with extended selection, sorting, and per-line voice assignment
- Dynamic audio mixer with Foley passthrough, ducking, and video muxing
- Batch folder dubbing with automatic video/subtitle pairing
"""

import os
import re
import json
import time
import math
import shutil
import threading
import uuid
import subprocess
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import numpy as np
import soundfile as sf
import sounddevice as sd

from modules.ai_worker import analyze, run_job
from modules.config import (
    SCRIPT_DIR, VOICES_DIR, SPEAKER_PROFILES_DIR, PROFILES_META_FILE,
    SAMPLE_RATE, SUPERTONIC_MALE_RANKED, HIGGS_PRECISIONS
)
from modules.audio_utils import (
    run_cmd, format_timestamp_srt, scan_voices_directory,
    get_all_available_voices, resolve_voice_for_subtitle, sort_treeview,
    extract_audio_from_video, separate_sources,
    extract_center_channel_for_diarization,
    record_voice_usage,
    get_or_create_reference_transcription, get_audio_duration,
    get_video_audio_tracks, pick_best_source_audio_track, validate_dubbing_reference
)
from modules.diarization import (
    load_speaker_profiles_meta, save_speaker_profiles_meta, _safe_profile_path,
    assign_supertonic_voices_to_speakers,
    build_speakers_dict,
    get_valid_voice_path, merge_continuous_subtitles,
    absorb_speakers_into_previous,
    assign_subtitles_to_speaker,
    rename_speaker
)
from modules.subtitles import (
    parse_srt_file, split_text_into_sentences_list, create_project_structure,
    load_or_init_project, save_project, sync_subtitles_with_disk,
    export_working_file, extract_clean_text_from_srt,
    import_working_file, is_batch_video_up_to_date, matches_diarization_settings,
    has_saved_cast, voice_assignment_signature, sync_dub_requests, batch_export_reason
)
from modules.mixer import (
    apply_studio_vocal_clarity, fit_audio_strictly_to_slot, dub_audio_problem,
    mix_and_export_video
)
from modules.tts import DynamicDubbingEngine, play_any_voice_sample, tts_cache_engine, validate_tts_language


DEFAULT_DUBBING_ENGINES = {"Supertonic (Local)": "supertonic", "Edge-TTS (Online)": "edge"}
CLONE_ENGINES = {
    "Higgs TTS 3": "higgs",
    "Chatterbox V3": "chatterbox",
    "Chatterbox Czech (Community)": "chatterbox",
    "XTTS-v2": "xtts",
}


def create_tab1_video_dubbing(parent_notebook, root, log_cb=print, prog_var=None, on_voice_added=None,
                              higgs_precision_var=None):
    tab_dubbing = ttk.Frame(parent_notebook)
    parent_notebook.add(tab_dubbing, text=" 🎬 1. Video Dubbing Studio (Supertonic, Edge & Clone) ")

    if prog_var is None:
        class _DummyProg:
            def config(self, *args, **kwargs):
                pass
        prog_var = _DummyProg()

    def log(msg):
        log_cb(msg)

    dub_state = {
        "video_path": "",
        "sub_path": "",
        "folders": {},
        "proj_file": "",
        "data": {},
        "cancel_requested": False
    }

    sub_tree_sort_state = {"col": None, "reverse": False}
    spk_tree_sort_state = {"col": None, "reverse": False}

    # TAB 1: VIDEO DUBBING STUDIO
    # ==========================================================================
    top_frame = ttk.LabelFrame(tab_dubbing, text=" 1. Input Files & Configuration ", padding=4)
    top_frame.pack(fill="x", padx=8, pady=(2, 1))
    top_frame.columnconfigure(0, weight=0)
    top_frame.columnconfigure(1, weight=1)
    top_frame.columnconfigure(2, weight=0)

    ttk.Label(top_frame, text="Video/Audio:").grid(row=0, column=0, sticky="w", padx=(0, 4), pady=1)
    video_entry = ttk.Combobox(top_frame)
    video_entry.grid(row=0, column=1, padx=(2, 4), pady=1, sticky="we")

    def auto_load_matching_subtitles(v_path):
        if not v_path or not os.path.exists(v_path):
            return
        tgt_l = lang_combo.get().strip()
        matched_sub = find_matching_subtitle(v_path, target_lang=tgt_l)
        if matched_sub:
            sub_entry.delete(0, tk.END)
            sub_entry.insert(0, matched_sub)
            mode_var.set("EXISTING_SRT")
            dub_state["data"]["sub_path"] = matched_sub
            log(f"[Subtitles] Automatically loaded matching subtitles: {os.path.basename(matched_sub)}")

    audio_track_map = {"0: Default": 0}

    def refresh_audio_tracks(v_path):
        audio_track_map.clear()
        tracks = get_video_audio_tracks(v_path)
        if not tracks:
            audio_track_map["0: Default"] = 0
            audio_track_combo["values"] = ["0: Default"]
            audio_track_combo.set("0: Default")
            return 0
        disp_list = []
        best_idx = pick_best_source_audio_track(tracks)
        best_disp = None
        for t in tracks:
            lbl = t["title"] or f"Audio {t['index'] + 1}"
            tag = " [AI Dub - Ignored]" if t["is_ai_dub"] else ""
            disp = f"{t['index']}: {lbl} ({t['language']}, {t['codec']}){tag}"
            disp_list.append(disp)
            audio_track_map[disp] = t["index"]
            if t["index"] == best_idx:
                best_disp = disp
        audio_track_combo["values"] = disp_list
        if best_disp:
            audio_track_combo.set(best_disp)
        elif disp_list:
            audio_track_combo.set(disp_list[0])
        if len(tracks) > 1 and any(t["is_ai_dub"] for t in tracks):
            log(f"[Audio] AI Dubbing track detected & ignored. Auto-selected track #{best_idx}.")
        return best_idx

    def get_selected_audio_track_index(v_path, is_batch=False):
        if is_batch:
            return pick_best_source_audio_track(get_video_audio_tracks(v_path))
        sel_disp = audio_track_var.get()
        if sel_disp in audio_track_map:
            return audio_track_map[sel_disp]
        return pick_best_source_audio_track(get_video_audio_tracks(v_path))

    def browse_video():
        fn = filedialog.askopenfilename(filetypes=[("Video/Audio", "*.mp4 *.mkv *.avi *.mov *.mp3 *.wav")])
        if fn:
            video_entry.delete(0, tk.END)
            video_entry.insert(0, fn)
            init_project_state(fn)
            auto_load_matching_subtitles(fn)
            refresh_audio_tracks(fn)

    def on_video_entry_change(event=None):
        v = video_entry.get().strip()
        if v and v != dub_state["video_path"] and os.path.isfile(v):
            init_project_state(v)
            sub_entry.delete(0, tk.END)
            auto_load_matching_subtitles(v)
            refresh_audio_tracks(v)

    video_entry.bind("<FocusOut>", on_video_entry_change)
    video_entry.bind("<Return>", on_video_entry_change)
    video_entry.bind("<<ComboboxSelected>>", on_video_entry_change)

    vid_btn_box = ttk.Frame(top_frame)
    vid_btn_box.grid(row=0, column=2, padx=(4, 0), pady=1, sticky="w")
    ttk.Button(vid_btn_box, text="Browse...", command=browse_video).pack(side="left")
    ttk.Label(vid_btn_box, text="Track:").pack(side="left", padx=(6, 2))
    audio_track_var = tk.StringVar(value="0: Default")
    audio_track_combo = ttk.Combobox(vid_btn_box, textvariable=audio_track_var, values=["0: Default"], width=22, state="readonly")
    audio_track_combo.pack(side="left", padx=(0, 2))

    ttk.Label(top_frame, text="Subtitles (.srt):").grid(row=1, column=0, sticky="w", padx=(0, 4), pady=1)
    sub_entry = ttk.Entry(top_frame)
    sub_entry.grid(row=1, column=1, padx=(2, 4), pady=1, sticky="we")

    def browse_sub():
        fn = filedialog.askopenfilename(filetypes=[("Subtitles", "*.srt *.ass")])
        if fn:
            sub_entry.delete(0, tk.END)
            sub_entry.insert(0, fn)

    sub_btn_box = ttk.Frame(top_frame)
    sub_btn_box.grid(row=1, column=2, padx=(4, 0), pady=1, sticky="w")
    ttk.Button(sub_btn_box, text="Browse...", command=browse_sub).pack(side="left")
    whisper_sub_btn = ttk.Button(sub_btn_box, text="🎙 Whisper", command=lambda: threading.Thread(target=task_transcribe_whisper, daemon=True).start())
    whisper_sub_btn.pack(side="left", padx=(4, 0))

    # Row 2: Mode A & B side-by-side + Dub/BG volume sliders
    mode_var = tk.StringVar(value="EXISTING_SRT")
    ttk.Label(top_frame, text="Mode:").grid(row=2, column=0, sticky="w", padx=(0, 4), pady=1)
    mode_vol_frame = ttk.Frame(top_frame)
    mode_vol_frame.grid(row=2, column=1, columnspan=2, sticky="we", pady=1)

    ttk.Radiobutton(mode_vol_frame, text="Mode A: Existing (.srt/.ass)", variable=mode_var, value="EXISTING_SRT").pack(side="left", padx=(0, 8))
    ttk.Radiobutton(mode_vol_frame, text="Mode B: Auto-transcribe", variable=mode_var, value="NO_SRT").pack(side="left", padx=(0, 14))

    ttk.Label(mode_vol_frame, text="Dub Vol:").pack(side="left", padx=(4, 2))
    dlg_vol_var = tk.DoubleVar(value=0.75)
    dlg_scale = ttk.Scale(mode_vol_frame, from_=0.50, to=1.40, variable=dlg_vol_var, orient="horizontal", length=80)
    dlg_scale.pack(side="left")
    dlg_lbl = ttk.Label(mode_vol_frame, text="75%", width=4)
    dlg_lbl.pack(side="left", padx=(2, 10))
    dlg_scale.config(command=lambda v: dlg_lbl.config(text=f"{int(float(v)*100)}%"))

    ttk.Label(mode_vol_frame, text="BG Vol:").pack(side="left", padx=(0, 2))
    bg_vol_var = tk.DoubleVar(value=1.00)
    bg_scale = ttk.Scale(mode_vol_frame, from_=0.50, to=1.40, variable=bg_vol_var, orient="horizontal", length=80)
    bg_scale.pack(side="left")
    bg_lbl = ttk.Label(mode_vol_frame, text="100%", width=5)
    bg_lbl.pack(side="left", padx=(2, 4))
    bg_scale.config(command=lambda v: bg_lbl.config(text=f"{int(float(v)*100)}%"))

    # Row 3: Engines, language, gender/F0 profile, max characters
    settings_frame = ttk.Frame(top_frame)
    settings_frame.grid(row=3, column=0, columnspan=3, sticky="w", pady=1)

    ttk.Label(settings_frame, text="Engine:").pack(side="left", padx=(0, 2))
    engine_var = tk.StringVar(value="Supertonic (Local)")
    engine_combo = ttk.Combobox(settings_frame, textvariable=engine_var, width=22, state="readonly")
    engine_combo.pack(side="left", padx=(2, 6))

    ttk.Label(settings_frame, text="Clone:").pack(side="left", padx=(0, 2))
    clone_var = tk.StringVar(value="Higgs TTS 3")
    clone_combo = ttk.Combobox(settings_frame, textvariable=clone_var, width=18, state="readonly")
    clone_combo.pack(side="left", padx=(2, 6))

    if higgs_precision_var is None:
        higgs_precision_var = tk.StringVar(master=root, value="NF4")
    ttk.Label(settings_frame, text="Higgs:").pack(side="left", padx=(0, 2))
    ttk.Combobox(settings_frame, textvariable=higgs_precision_var, values=HIGGS_PRECISIONS,
                 width=5, state="readonly").pack(side="left", padx=(2, 6))

    ttk.Label(settings_frame, text="Lang:").pack(side="left", padx=(0, 2))
    lang_combo = ttk.Combobox(settings_frame, values=["cs", "sk", "ja", "en", "de", "pl"], width=4, state="readonly")
    lang_combo.set("cs")
    lang_combo.pack(side="left", padx=(2, 6))

    def update_engine_options():
        language = lang_combo.get()
        clone_labels = {}
        if language in ("cs", "ja"):
            chatterbox_label = "Chatterbox V3" if language == "ja" else "Chatterbox Czech (Community)"
            clone_labels.update({"Higgs TTS 3": "higgs", chatterbox_label: "chatterbox"})
        clone_labels["XTTS-v2"] = "xtts"
        old_engine = engine_var.get()
        old_clone = clone_var.get()
        if language == "cs":
            old_engine = old_engine.replace("Chatterbox V3", "Chatterbox Czech (Community)")
            old_clone = old_clone.replace("Chatterbox V3", "Chatterbox Czech (Community)")
        elif language == "ja":
            old_engine = old_engine.replace("Chatterbox Czech (Community)", "Chatterbox V3")
            old_clone = old_clone.replace("Chatterbox Czech (Community)", "Chatterbox V3")
        clone_combo["values"] = tuple(clone_labels)
        default_labels = [*DEFAULT_DUBBING_ENGINES, "Clone Character Voices"]
        default_labels.extend(label for label, key in clone_labels.items() if key != "xtts")
        engine_combo["values"] = default_labels
        engine_var.set(old_engine if old_engine in default_labels else "Supertonic (Local)")
        default_clone = "Higgs TTS 3" if "Higgs TTS 3" in clone_labels else "XTTS-v2"
        clone_var.set(old_clone if old_clone in clone_labels else default_clone)

    def selected_engines():
        default = engine_var.get()
        clone = CLONE_ENGINES[clone_var.get()]
        if default == "Clone Character Voices":
            return clone, clone
        return (DEFAULT_DUBBING_ENGINES | CLONE_ENGINES)[default], clone

    def synthesis_settings():
        return lang_combo.get().strip(), *selected_engines(), higgs_precision_var.get()

    update_engine_options()

    ttk.Label(settings_frame, text="F0:").pack(side="left", padx=(0, 2))
    pitch_profile_var = tk.StringVar(value="Asia (China, Japan, Korea)")
    pitch_combo = ttk.Combobox(settings_frame, textvariable=pitch_profile_var, values=["Asia (China, Japan, Korea)", "Western / Europe (US, EU)"], width=22, state="readonly")
    pitch_combo.pack(side="left", padx=(2, 6))

    def on_pitch_profile_change(event=None):
        speakers = dub_state["data"].get("speakers", {})
        if speakers:
            cur_p = pitch_profile_var.get()
            assign_supertonic_voices_to_speakers(speakers, profile=cur_p)
            save_project(dub_state["data"], dub_state["proj_file"])
            refresh_speaker_table()
            refresh_subtitle_table()
            log(f"[Profile] Character voices re-assigned according to profile: {cur_p}")

    pitch_combo.bind("<<ComboboxSelected>>", on_pitch_profile_change)

    ttk.Label(settings_frame, text="Max:").pack(side="left", padx=(0, 2))
    max_spk_spin = ttk.Spinbox(settings_frame, from_=2, to=15, width=3)
    max_spk_spin.set(6)
    max_spk_spin.pack(side="left")

    # Row 4: All boolean options on a single compact row
    voice_settings = ttk.Frame(top_frame)
    voice_settings.grid(row=4, column=0, columnspan=3, sticky="w", pady=1)

    sep_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(voice_settings, text="Separate Audio (HTDemucs)", variable=sep_var).pack(side="left", padx=(0, 8))

    deepfilter_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(voice_settings, text="Clean Speech", variable=deepfilter_var).pack(side="left", padx=(0, 8))

    dynamic_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(
        voice_settings, text="Dynamic Characters", variable=dynamic_var,
        command=lambda: max_spk_spin.configure(state="disabled" if dynamic_var.get() else "normal"),
    ).pack(side="left", padx=(0, 8))

    force_reanalyze_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(voice_settings, text="Force re-analyze", variable=force_reanalyze_var).pack(side="left", padx=(0, 8))

    keep_existing_dubs_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(voice_settings, text="Add AI dubbing", variable=keep_existing_dubs_var).pack(side="left", padx=(0, 8))

    verify_dubs_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(voice_settings, text="Check Existing Dubs", variable=verify_dubs_var).pack(side="left", padx=(0, 8))

    recursive_scan_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(voice_settings, text="Recursive Scan", variable=recursive_scan_var,
                    command=lambda: refresh_video_list()).pack(side="left")

    # Middle horizontal split: Detected Characters (left) & Known Voice Profiles (right)
    middle_pane = ttk.PanedWindow(tab_dubbing, orient="horizontal")
    middle_pane.pack(fill="x", padx=8, pady=2)

    mid_frame = ttk.LabelFrame(middle_pane, text=" 2. Detected Characters ", padding=3)
    middle_pane.add(mid_frame, weight=3)

    spk_table_wrap = ttk.Frame(mid_frame)
    spk_table_wrap.pack(fill="both", expand=True)

    columns = ("speaker", "duration", "gender", "mode", "voice_ref")
    spk_tree = ttk.Treeview(spk_table_wrap, columns=columns, show="headings", height=4, selectmode="extended")
    
    spk_tree.heading("speaker", text="Character")
    spk_tree.heading("duration", text="Duration")
    spk_tree.heading("gender", text="Gender")
    spk_tree.heading("mode", text="Mode")
    spk_tree.heading("voice_ref", text="Assigned Voice")

    spk_tree.column("speaker", width=85, anchor="center")
    spk_tree.column("duration", width=65, anchor="center")
    spk_tree.column("gender", width=78, anchor="center")
    spk_tree.column("mode", width=95, anchor="w")
    spk_tree.column("voice_ref", width=185, anchor="w")
    spk_tree.pack(side="left", fill="both", expand=True)

    tree_scroll = ttk.Scrollbar(spk_table_wrap, orient="vertical", command=spk_tree.yview)
    spk_tree.configure(yscrollcommand=tree_scroll.set)
    tree_scroll.pack(side="right", fill="y")

    tbl_btn_frame = ttk.Frame(mid_frame)
    tbl_btn_frame.pack(fill="x", pady=(2, 0))
    tbl_btn_row1 = ttk.Frame(tbl_btn_frame)
    tbl_btn_row1.pack(fill="x", pady=1)
    tbl_btn_row2 = ttk.Frame(tbl_btn_frame)
    tbl_btn_row2.pack(fill="x", pady=1)

    def refresh_speaker_table():
        if 'update_spk_voices_dropdown' in locals() or 'update_spk_voices_dropdown' in globals():
            update_spk_voices_dropdown()
        if 'update_sub_speakers_dropdown' in locals() or 'update_sub_speakers_dropdown' in globals():
            update_sub_speakers_dropdown()
        for row in spk_tree.get_children():
            spk_tree.delete(row)
        speakers = dub_state["data"].get("speakers", {})
        default_engine, _ = selected_engines()

        for spk_id, d in sorted(speakers.items()):
            dur_str = f"{d.get('total_duration', 0):.1f} s"

            # Always display gender directly from the assigned character metadata
            if d.get("gender") == "female" or d.get("is_female") is True:
                gender_label = "Female 👩"
            elif d.get("gender") == "male" or d.get("is_female") is False:
                gender_label = "Male 👨"
            else:
                prof_val = pitch_profile_var.get()
                is_asia_prof = "ázia" in prof_val.lower() or "azia" in prof_val.lower() or "asia" in prof_val.lower()
                split_thresh = 165.0 if is_asia_prof else 155.0
                gender_label = "Female 👩" if d.get("avg_f0", 140.0) >= split_thresh else "Male 👨"

            if d.get("is_profile") and d.get("assigned_voice"):
                v_name = f"🎭 {d['assigned_voice']}"
                mode_str = "Voice Profile"
            elif d.get("custom_voice_path"):
                v_name = f"Custom WAV: {os.path.basename(d['custom_voice_path'])}"
                mode_str = "Custom Clone"
            elif default_engine == "supertonic":
                v_name = f"⚡ Supertonic [{d.get('supertonic_voice', 'M1')}]"
                mode_str = "Supertonic"
            elif default_engine == "edge":
                edge_v = "cs-CZ-VlastaNeural" if d.get("avg_f0", 140.0) >= 175.0 else "cs-CZ-AntoninNeural"
                v_name = f"🎙️ Edge: {edge_v}"
                mode_str = "Edge-TTS"
            else:
                v_name = os.path.basename(d.get("voice_path") or d.get("preview_file") or "Model Voice")
                mode_str = clone_var.get() if engine_var.get() == "Clone Character Voices" else engine_var.get()

            spk_tree.insert("", tk.END, values=(
                spk_id,
                dur_str,
                gender_label,
                mode_str,
                v_name
            ))

    def play_preview():
        sel = spk_tree.selection()
        if not sel:
            messagebox.showinfo("Info", "Please select a character from the list.")
            return
        spk_id = spk_tree.item(sel[0])["values"][0]
        spk_data = dub_state["data"].get("speakers", {}).get(spk_id, {})
        eng = engine_var.get()

        try:
            if "Supertonic" in eng and not spk_data.get("custom_voice_path"):
                v_name = spk_data.get("supertonic_voice", "M1")
                test_wav = os.path.join(VOICES_DIR, f"preview_st_{v_name}.wav")
                if not os.path.exists(test_wav):
                    run_job("preview", log, voice=v_name, lang=lang_combo.get().strip(),
                            text="This is a sample voice for dubbing synthesized with Supertonic.",
                            output=test_wav)
                data, sr = sf.read(test_wav)
                sd.stop()
                sd.play(data, sr)
                return

            v_path = get_valid_voice_path(spk_id, dub_state)
            if not v_path or not os.path.exists(v_path):
                messagebox.showwarning("Notice", f"Voice for {spk_id} was not found.")
                return
            data, sr = sf.read(v_path)
            sd.stop()
            sd.play(data, sr)
        except Exception as e:
            messagebox.showwarning("Notice", f"Playback error: {str(e)}")

    def cycle_supertonic_voice():
        sel = spk_tree.selection()
        if not sel:
            messagebox.showinfo("Info", "Please select a character from the table.")
            return
        spk_id = spk_tree.item(sel[0])["values"][0]
        spk_data = dub_state["data"]["speakers"][spk_id]
        is_fem = spk_data.get("avg_f0", 140.0) >= 165.0
        pool = SUPERTONIC_FEMALE_VOICES if is_fem else SUPERTONIC_MALE_VOICES
        curr_v = spk_data.get("supertonic_voice", pool[0])
        
        curr_idx = pool.index(curr_v) if curr_v in pool else -1
        next_v = pool[(curr_idx + 1) % len(pool)]
        spk_data["supertonic_voice"] = next_v
        
        # Aktualizujeme aj repliky danej postavy, ktoré nemajú explicitný prepis
        for sub in dub_state["data"].get("subtitles", []):
            if sub.get("speaker") == spk_id:
                sub["assigned_voice"] = f"⚡ Supertonic [{next_v}]"
                sub["voice_override"] = True

        save_project(dub_state["data"], dub_state["proj_file"])
        refresh_speaker_table()
        refresh_subtitle_table()
        log(f"[Voice] {spk_id} switched to Supertonic [{next_v}]")

    def assign_custom_voice():
        sel = spk_tree.selection()
        if not sel:
            messagebox.showinfo("Info", "Please select a character from the list.")
            return
        spk_id = spk_tree.item(sel[0])["values"][0]
        fn = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3 *.flac *.m4a")])
        if fn:
            target_wav = os.path.join(dub_state["folders"]["speakers"], f"{spk_id}_custom_{os.path.basename(fn)}.wav")
            cmd = ["ffmpeg", "-y", "-i", fn, "-ar", str(SAMPLE_RATE), "-ac", "1", target_wav]
            run_cmd(cmd)
            custom_voice_name = os.path.splitext(os.path.basename(fn))[0]
            
            # Ak pri zdrojovom súbore existuje .txt, skopírujeme ho k cieľovému
            src_txt = os.path.splitext(fn)[0] + ".txt"
            if os.path.exists(src_txt):
                shutil.copy2(src_txt, os.path.splitext(target_wav)[0] + ".txt")

            dub_state["data"]["speakers"][spk_id]["custom_voice_path"] = target_wav
            dub_state["data"]["speakers"][spk_id]["mode"] = f"Vlastný WAV ({custom_voice_name})"
            
            # Nastavíme aj pre repliky tejto postavy
            for sub in dub_state["data"].get("subtitles", []):
                if sub.get("speaker") == spk_id:
                    sub["assigned_voice"] = f"🧬 [Klon] {custom_voice_name}"

            save_project(dub_state["data"], dub_state["proj_file"])
            refresh_speaker_table()
            refresh_subtitle_table()

    ttk.Label(tbl_btn_row1, text="Voice:").pack(side="left", padx=(0, 2))
    spk_voice_combo = ttk.Combobox(tbl_btn_row1, width=26, state="readonly")
    spk_voice_combo.pack(side="left", padx=2)
    spk_voice_combo.bind("<Return>", lambda e: play_speaker_voice_preview())

    def update_spk_voices_dropdown():
        tgt_l = lang_combo.get().strip() if 'lang_combo' in locals() or 'lang_combo' in globals() else "cs"
        cat, vmap = get_all_available_voices(tgt_l)
        spk_voice_combo['values'] = cat
        if cat and not spk_voice_combo.get():
            spk_voice_combo.set(cat[0])

    # Populate immediately on creation!
    update_spk_voices_dropdown()

    def on_speaker_select(event=None):
        if not spk_voice_combo['values']:
            update_spk_voices_dropdown()
        sel = spk_tree.selection()
        if not sel:
            return
        spk_id = spk_tree.item(sel[0])["values"][0]
        if 'sub_speaker_combo' in locals() or 'sub_speaker_combo' in globals():
            if spk_id in (sub_speaker_combo["values"] or ()):
                sub_speaker_combo.set(spk_id)
        spk_data = dub_state["data"].get("speakers", {}).get(spk_id, {})
        cur_v = spk_data.get("assigned_voice") or spk_data.get("supertonic_voice")
        if cur_v:
            cur_v_lower = str(cur_v).lower()
            for val in spk_voice_combo["values"]:
                if cur_v_lower in val.lower() or val.lower() in cur_v_lower:
                    spk_voice_combo.set(val)
                    break

    spk_tree.bind("<<TreeviewSelect>>", on_speaker_select)

    def assign_selected_voice_to_speaker():
        sel = spk_tree.selection()
        if not sel:
            messagebox.showinfo("Selection", "Please select a character from the table first.")
            return
        chosen = spk_voice_combo.get()
        if not chosen:
            messagebox.showinfo("Voice", "Please select a voice from the dropdown list.")
            return

        cat, vmap = get_all_available_voices(lang_combo.get().strip())
        v_info = vmap.get(chosen, {})

        for item_id in sel:
            spk_id = spk_tree.item(item_id)["values"][0]
            spk_data = dub_state["data"]["speakers"].setdefault(spk_id, {})

            if v_info.get("type") == "supertonic":
                v_id = v_info["voice_id"]
                spk_data["supertonic_voice"] = v_id
                spk_data["custom_voice_path"] = ""
                spk_data["mode"] = "Supertonic"
                assigned_label = f"⚡ Supertonic [{v_id}]"
                # If user manually assigns an F voice, mark as female; if M voice, mark as male
                if str(v_id).upper().startswith("F"):
                    spk_data["gender"] = "female"
                    spk_data["is_female"] = True
                elif str(v_id).upper().startswith("M"):
                    spk_data["gender"] = "male"
                    spk_data["is_female"] = False
            elif v_info.get("type") == "edge":
                v_id = v_info["voice_id"]
                spk_data["edge_voice"] = v_id
                spk_data["custom_voice_path"] = ""
                spk_data["mode"] = f"Edge-TTS ({v_id})"
                assigned_label = f"🎙️ [Edge] {v_id}"
            elif v_info.get("type") == "clone":
                v_path = v_info.get("path", "")
                spk_data["custom_voice_path"] = v_path
                spk_data["mode"] = f"Vlastný WAV ({v_info.get('voice_id')})"
                assigned_label = f"🧬 [Klon] {v_info.get('voice_id')}"
            else:
                assigned_label = chosen

            spk_data["assigned_voice"] = assigned_label

            # Aktualizujeme aj všetky doterajšie repliky danej postavy
            for sub in dub_state["data"].get("subtitles", []):
                if sub.get("speaker") == spk_id:
                    sub["assigned_voice"] = assigned_label
                    sub["voice_override"] = True

        record_voice_usage(chosen)
        update_spk_voices_dropdown()
        update_tab1_voices_dropdown()
        spk_voice_combo.set(chosen)
        save_project(dub_state["data"], dub_state["proj_file"])
        refresh_speaker_table()
        refresh_subtitle_table()
        log(f"[Character] Voice successfully assigned to character: {chosen}")

    def preview_voice(chosen):
        language, _, clone_model, precision = synthesis_settings()

        def worker():
            try:
                ok, msg = play_any_voice_sample(chosen, target_lang=language, log_cb=log,
                                                clone_model=clone_model, higgs_precision=precision)
            except Exception as exc:
                ok, msg = False, str(exc)
            if not ok:
                root.after(0, messagebox.showwarning, "Voice Preview", msg)

        threading.Thread(target=worker, daemon=True).start()

    def play_speaker_voice_preview():
        chosen = spk_voice_combo.get()
        if not chosen:
            sel = spk_tree.selection()
            if sel:
                spk_id = spk_tree.item(sel[0])["values"][0]
                spk_data = dub_state["data"].get("speakers", {}).get(spk_id, {})
                chosen = spk_data.get("assigned_voice")
        if not chosen:
            messagebox.showinfo("Info", "Select a voice in the dropdown to listen to a preview.")
            return
        preview_voice(chosen)

    def play_speaker_original_clip():
        sel = spk_tree.selection()
        if not sel:
            messagebox.showinfo("Info", "Please select a character from the table first.")
            return
        spk_id = spk_tree.item(sel[0])["values"][0]
        spk_data = dub_state["data"].get("speakers", {}).get(spk_id, {})
        clip_path = spk_data.get("preview_file")
        if not (clip_path and os.path.exists(clip_path)):
            spk_dir = dub_state.get("folders", {}).get("speakers")
            if spk_dir:
                clip_path = os.path.join(spk_dir, f"{spk_id}_clean_voice.wav")
        if not (clip_path and os.path.exists(clip_path)):
            messagebox.showwarning(
                "Notice",
                f"Original voice clip for {spk_id} was not found.\n\n"
                "Please run '1. Analyze & Diarize' first to separate audio and extract character clips."
            )
            return
        try:
            data, sr = sf.read(clip_path)
            sd.stop()
            sd.play(data, sr)
            log(f"[Playback] Playing original clip for {spk_id}: {os.path.basename(clip_path)}")
        except Exception as e:
            messagebox.showwarning("Notice", f"Playback error: {e}")

    def merge_selected_speakers():
        sel = spk_tree.selection()
        if len(sel) < 2:
            messagebox.showinfo(
                "Merge Characters",
                "Please select at least 2 characters in the table to merge (hold Ctrl or Shift while clicking)."
            )
            return

        spk_ids = [spk_tree.item(item_id)["values"][0] for item_id in sel]
        target_spk = spk_ids[0]
        source_spks = spk_ids[1:]

        speakers = dub_state["data"].setdefault("speakers", {})
        if target_spk not in speakers:
            messagebox.showerror("Error", f"Target character '{target_spk}' not found in project.")
            return

        confirm = messagebox.askyesno(
            "Confirm Character Merge",
            f"Are you sure you want to merge character(s) {', '.join(source_spks)} into '{target_spk}'?\n\n"
            f"All dialogue lines belonging to {', '.join(source_spks)} will be reassigned to '{target_spk}'."
        )
        if not confirm:
            return

        target_data = speakers[target_spk]
        target_voice = target_data.get("assigned_voice") or f"⚡ Supertonic [{target_data.get('supertonic_voice', 'M1')}]"

        # 1. Merge segments and durations
        for src_id in source_spks:
            if src_id in speakers:
                src_data = speakers[src_id]
                target_data["segments"].extend(src_data.get("segments", []))
                target_data["total_duration"] += src_data.get("total_duration", 0.0)
                del speakers[src_id]

        # 2. Recalculate robust avg_f0 for target character across combined segments
        all_pitches = [s["f0"] for s in target_data["segments"] if "f0" in s and 65.0 < s["f0"] < 350.0]
        if len(all_pitches) >= 2:
            p_arr = np.array(all_pitches, dtype=np.float32)
            p20, p80 = np.percentile(p_arr, 20), np.percentile(p_arr, 80)
            robust = p_arr[(p_arr >= p20) & (p_arr <= p80)]
            target_data["avg_f0"] = float(np.median(robust if len(robust) > 0 else p_arr))
        elif all_pitches:
            target_data["avg_f0"] = float(all_pitches[0])

        # 3. Update all subtitle lines belonging to the merged characters
        subtitles = dub_state["data"].get("subtitles", [])
        reassigned_count = 0
        for sub in subtitles:
            if sub.get("speaker") in source_spks:
                sub["speaker"] = target_spk
                sub["assigned_voice"] = target_voice
                reassigned_count += 1

        save_project(dub_state["data"], dub_state["proj_file"])
        refresh_speaker_table()
        refresh_subtitle_table()

        log(f"[Characters] Successfully merged {', '.join(source_spks)} into {target_spk} ({reassigned_count} dialogue lines reassigned).")
        msg_txt = f"Successfully merged {', '.join(source_spks)} into {target_spk}!\n\nUpdated {reassigned_count} dialogue lines to {target_spk}."
        messagebox.showinfo("Characters Merged", msg_txt)

    def reassign_selected_speakers_to_previous():
        sel = spk_tree.selection()
        if not sel:
            messagebox.showinfo("Assign to Previous", "Please select one or more characters in the table first.")
            return

        spk_ids = [spk_tree.item(item_id)["values"][0] for item_id in sel]
        speakers = dub_state["data"].setdefault("speakers", {})
        subtitles = dub_state["data"].get("subtitles", [])
        selected_set = set(spk_ids)
        line_count = sum(1 for s in subtitles if s.get("speaker") in selected_set)
        remaining_exists = any(s.get("speaker") not in selected_set for s in subtitles)

        if not remaining_exists:
            messagebox.showwarning(
                "Assign to Previous",
                "Cannot reassign all characters. At least one other character must remain to receive the lines."
            )
            return

        confirm = messagebox.askyesno(
            "Confirm Reassign to Previous",
            f"Reassign all {line_count} line(s) from {', '.join(spk_ids)} to the preceding character/voice?\n\n"
            "Lines at the very start of the timeline fall back to the nearest following character.\n"
            "The selected character(s) will be removed from the character list."
        )
        if not confirm:
            return

        try:
            reassigned, fallback_next, target_counts = absorb_speakers_into_previous(
                subtitles, speakers, spk_ids
            )
        except ValueError as exc:
            messagebox.showwarning("Assign to Previous", str(exc))
            return

        dub_state["data"]["steps_completed"]["final_export"] = False
        save_project(dub_state["data"], dub_state["proj_file"])
        refresh_speaker_table()
        refresh_subtitle_table()

        breakdown = ", ".join(f"{name}: {count}" for name, count in sorted(target_counts.items())) or "none"
        tail_note = f" ({fallback_next} leading line(s) assigned to next character)" if fallback_next else ""
        log(f"[Characters] Reassigned {reassigned} line(s) from {', '.join(spk_ids)} to previous voice(s){tail_note} [{breakdown}].")
        messagebox.showinfo(
            "Reassigned to Previous",
            f"Reassigned {reassigned} line(s) from {', '.join(spk_ids)}.{tail_note}\n\nTargets: {breakdown}"
        )

    def rename_selected_speaker():
        sel = spk_tree.selection()
        if len(sel) != 1:
            messagebox.showinfo("Rename Character", "Please select exactly one character to rename.")
            return
        old_name = str(spk_tree.item(sel[0])["values"][0])
        new_name = simpledialog.askstring(
            "Rename Character",
            f"Enter new name for '{old_name}':",
            initialvalue=old_name,
            parent=root,
        )
        if new_name is None or new_name.strip() == old_name:
            return
        try:
            updated = rename_speaker(
                dub_state["data"].get("subtitles", []),
                dub_state["data"].setdefault("speakers", {}),
                old_name,
                new_name,
            )
        except ValueError as exc:
            messagebox.showwarning("Rename Character", str(exc))
            return

        cleaned = new_name.strip()
        save_project(dub_state["data"], dub_state["proj_file"])
        refresh_speaker_table()
        refresh_subtitle_table()
        if cleaned in (sub_speaker_combo["values"] or ()):
            sub_speaker_combo.set(cleaned)
        log(f"[Characters] Renamed '{old_name}' -> '{cleaned}' ({updated} dialogue line(s) updated).")

    ttk.Button(tbl_btn_row1, text="▶ Test", width=6, command=play_speaker_voice_preview).pack(side="left", padx=2)
    ttk.Button(tbl_btn_row1, text="✔ Assign", style="Accent.TButton", command=assign_selected_voice_to_speaker).pack(side="left", padx=2)
    ttk.Button(tbl_btn_row1, text="▶ Orig.", width=6, command=play_speaker_original_clip).pack(side="left", padx=2)
    ttk.Button(tbl_btn_row2, text="🔗 Merge", command=merge_selected_speakers).pack(side="left", padx=2)
    ttk.Button(tbl_btn_row2, text="↩ Assign to Prev", command=reassign_selected_speakers_to_previous).pack(side="left", padx=2)
    ttk.Button(tbl_btn_row2, text="✏️ Rename", command=rename_selected_speaker).pack(side="left", padx=2)

    # Compact Known Voice Profiles panel (right side of middle_pane)
    prof_frame = ttk.LabelFrame(middle_pane, padding=3)
    middle_pane.add(prof_frame, weight=2)

    prof_table_wrap = ttk.Frame(prof_frame)
    prof_table_wrap.pack(fill="both", expand=True)

    prof_tree = ttk.Treeview(prof_table_wrap, columns=("active", "name", "voice"), show="headings", height=4, selectmode="extended")
    prof_tree.heading("active", text="On")
    prof_tree.heading("name", text="Profile Name")
    prof_tree.heading("voice", text="Assigned Voice")
    prof_tree.column("active", width=36, anchor="center", stretch=False)
    prof_tree.column("name", width=140, anchor="w")
    prof_tree.column("voice", width=170, anchor="w")
    prof_tree.pack(side="left", fill="both", expand=True)

    prof_scroll = ttk.Scrollbar(prof_table_wrap, orient="vertical", command=prof_tree.yview)
    prof_tree.configure(yscrollcommand=prof_scroll.set)
    prof_scroll.pack(side="right", fill="y")

    def on_profile_selection(event=None):
        selected = prof_tree.selection()
        enabled = sum(prof_tree.set(name, "active") == "✓" for name in selected)
        scope = f"{enabled}/{len(selected)} selected" if selected else "All enabled"
        prof_frame.configure(text=f" Known Profiles ({scope}) ")

    prof_tree.bind("<<TreeviewSelect>>", on_profile_selection)

    def refresh_profiles_table():
        selected = prof_tree.selection()
        focus = prof_tree.focus()
        scroll = prof_tree.yview()[0]
        for r in prof_tree.get_children():
            prof_tree.delete(r)
        meta = load_speaker_profiles_meta()
        for pname, info in sorted(meta.items()):
            mark = "✓" if info.get("enabled", True) else "☐"
            prof_tree.insert("", tk.END, iid=pname, values=(mark, pname, info.get("voice", "⚡ Supertonic [M1]")))
        prof_tree.selection_set([name for name in selected if name in meta])
        if focus in meta:
            prof_tree.focus(focus)
        prof_tree.yview_moveto(scroll)
        on_profile_selection()

    def toggle_selected_profile(event=None):
        if event is not None:
            item = prof_tree.identify_row(event.y)
            col = prof_tree.identify_column(event.x)
            if not item or col != "#1" or event.state & 0x0005:
                return
            sel = [item]
        else:
            sel = prof_tree.selection()
            if not sel:
                messagebox.showinfo("Profiles", "Select a profile to toggle On/Off.")
                return
        meta = load_speaker_profiles_meta()
        for item in sel:
            if item in meta:
                meta[item]["enabled"] = not meta[item].get("enabled", True)
        save_speaker_profiles_meta(meta)
        refresh_profiles_table()
        return "break"

    prof_tree.bind("<Button-1>", toggle_selected_profile)
    prof_tree.bind("<Control-a>", lambda e: prof_tree.selection_set(prof_tree.get_children()))
    prof_tree.bind("<Escape>", lambda e: prof_tree.selection_remove(prof_tree.selection()))

    def delete_selected_profile():
        sel = prof_tree.selection()
        if len(sel) != 1:
            messagebox.showinfo("Profiles", "Select exactly one profile to delete.")
            return
        pname = sel[0]
        if not messagebox.askyesno("Delete Profile", f"Delete voice profile '{pname}'?"):
            return
        meta = load_speaker_profiles_meta()
        fname = meta.get(pname, {}).get("file", f"{pname}.wav")
        candidates = [fname, f"{pname}.npy"]
        try:
            for entry in os.listdir(SPEAKER_PROFILES_DIR):
                if entry.startswith(f"{pname}.") and entry.endswith(".npy"):
                    candidates.append(entry)
        except Exception:
            pass
        for candidate in candidates:
            try:
                p = _safe_profile_path(candidate)
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
        if pname in meta:
            del meta[pname]
            save_speaker_profiles_meta(meta)
        refresh_profiles_table()
        log(f"[Profiles] Deleted profile '{pname}'.")

    def get_selected_profile_threshold():
        val = prof_sens_var.get()
        if "Strict" in val:
            return 0.58
        if "Loose" in val:
            return 0.42
        return 0.50

    def analysis_settings():
        """Snapshot Tk controls once for a single analysis or the entire batch."""
        selected = prof_tree.selection()
        profiles = {}
        for name, info in load_speaker_profiles_meta().items():
            if not info.get("enabled", True) or (selected and name not in selected):
                continue
            path = Path(_safe_profile_path(info.get("file", f"{name}.wav")))
            if path.is_file():
                profiles[name] = [info.get("voice"), path.name, path.stat().st_mtime_ns]
        return dict(max_speakers=None if dynamic_var.get() else int(max_spk_spin.get()),
                    profile_names=sorted(profiles) if selected else None, profiles=profiles,
                    profile=pitch_profile_var.get(),
                    similarity_threshold=get_selected_profile_threshold(),
                    clean_speech=deepfilter_var.get(), separate=sep_var.get())

    def analyze_characters(audio, lines, settings, preview_dir):
        return analyze(audio, lines, preview_dir=preview_dir, log_cb=log,
                       max_speakers=settings["max_speakers"], profile=settings["profile"],
                       profile_names=list(settings["profiles"]),
                       similarity_threshold=settings["similarity_threshold"])

    def reapply_profiles_to_current_project():
        if analyze_btn.instate(["disabled"]):
            return
        segments = dub_state["data"].get("subtitles", [])
        if not segments:
            messagebox.showinfo("Profiles", "Load or analyze a video/subtitle project first.")
            return
        speech_audio = (
            dub_state["data"].get("diarization_source")
            or dub_state["data"].get("diarization_audio")
            or dub_state["data"].get("vocals_audio")
            or dub_state["data"].get("extracted_audio")
        )
        if not speech_audio or not os.path.exists(speech_audio):
            messagebox.showwarning("Profiles", "Audio track not found yet. Please run 'Analyze & Detect Characters' first.")
            return

        settings = analysis_settings()
        project = dub_state["data"]
        project_file = dub_state["proj_file"]
        preview_dir = dub_state["folders"]["speakers"]
        enhanced_wav = os.path.join(dub_state["folders"]["audio"], "diarization_enhanced.wav")
        controls = (apply_profiles_btn, analyze_btn, dub_btn, batch_dub_btn)

        def set_controls(state):
            for button in controls:
                button.configure(state=state)

        def worker():
            try:
                diar_audio = speech_audio
                if settings["clean_speech"] and diar_audio != enhanced_wav:
                    diar_audio = run_job("enhance", log, input_wav=diar_audio, output_wav=enhanced_wav)
                log(f"[Profiles] Applying voice profiles (threshold={settings['similarity_threshold']:.2f})...")
                new_segs, new_spks = analyze_characters(diar_audio, segments, settings, preview_dir)
                if dub_state["data"] is not project:
                    log("[Profiles] The active project changed. Results discarded.")
                    return
                project.update(subtitles=new_segs, speakers=new_spks, diarization_settings=settings,
                               diarization_audio=diar_audio)
                project["steps_completed"]["diarization"] = True
                project["steps_completed"]["final_export"] = False
                save_project(project, project_file)
                root.after(0, refresh_speaker_table)
                root.after(0, refresh_subtitle_table)
                log("[Profiles] Voice profiles applied to current project.")
            except Exception as exc:
                log(f"[Profiles Error] {exc}")
                root.after(0, messagebox.showerror, "Profile Error", str(exc))
            finally:
                root.after(0, set_controls, "normal")

        set_controls("disabled")
        threading.Thread(target=worker, daemon=True).start()

    prof_ctrl = ttk.Frame(prof_frame)
    prof_ctrl.pack(fill="x", pady=(2, 0))

    prof_r1 = ttk.Frame(prof_ctrl)
    prof_r1.pack(fill="x", pady=1)
    ttk.Label(prof_r1, text="Match:").pack(side="left", padx=(0, 2))
    prof_sens_var = tk.StringVar(value="Balanced (0.50)")
    prof_sens_combo = ttk.Combobox(prof_r1, textvariable=prof_sens_var, values=["Strict (0.58)", "Balanced (0.50)", "Loose (0.42)"], width=13, state="readonly")
    prof_sens_combo.pack(side="left", padx=2)
    apply_profiles_btn = ttk.Button(prof_r1, text="🔄 Apply", style="Accent.TButton",
                                    command=reapply_profiles_to_current_project)
    apply_profiles_btn.pack(side="left", padx=2)
    ttk.Button(prof_r1, text="On/Off", command=lambda: toggle_selected_profile(None)).pack(side="left", padx=2)

    prof_r2 = ttk.Frame(prof_ctrl)
    prof_r2.pack(fill="x", pady=1)
    ttk.Button(prof_r2, text="Clear", command=lambda: prof_tree.selection_remove(prof_tree.selection())).pack(side="left", padx=2)
    ttk.Button(prof_r2, text="🗑 Delete", command=delete_selected_profile).pack(side="left", padx=2)
    ttk.Button(prof_r2, text="📁 Folder", command=lambda: os.startfile(SPEAKER_PROFILES_DIR) if os.name == 'nt' else subprocess.run(['xdg-open', SPEAKER_PROFILES_DIR])).pack(side="left", padx=2)

    refresh_profiles_table()

    # 4. Pack bottom execution bar BEFORE the expanding subtitle table so it is never clipped
    dub_ctrl_frame = ttk.LabelFrame(tab_dubbing, text=" 4. Dubbing Execution ", padding=4)
    dub_ctrl_frame.pack(side="bottom", fill="x", padx=8, pady=(2, 4))

    btn_row = ttk.Frame(dub_ctrl_frame)
    btn_row.pack(fill="x", pady=1)

    analyze_btn = ttk.Button(btn_row, text="▶ 1. Analyze & Diarize", style="Accent.TButton")
    analyze_btn.pack(side="left", padx=3)

    export_work_btn = ttk.Button(btn_row, text="Export Translation")
    export_work_btn.pack(side="left", padx=3)

    import_work_btn = ttk.Button(btn_row, text="Import Translation")
    import_work_btn.pack(side="left", padx=3)

    dub_btn = ttk.Button(btn_row, text="🚀 2. Generate Dub & Export Video", style="Accent.TButton")
    dub_btn.pack(side="left", padx=3)

    batch_dub_btn = ttk.Button(btn_row, text="🚀 Batch Dubbing (Folder)", style="Accent.TButton")
    batch_dub_btn.pack(side="left", padx=3)

    reset_proj_btn = ttk.Button(btn_row, text="🗑️ Clear Cache")
    reset_proj_btn.pack(side="left", padx=3)

    cancel_btn = ttk.Button(btn_row, text="⏹ Cancel", state="disabled")
    cancel_btn.pack(side="right", padx=3)

    # 3. Subtitles & Voice Assignment table (fills remaining space)
    sub_frame = ttk.LabelFrame(tab_dubbing, text=" 3. Subtitles & Voice Assignment (Ctrl/Shift selection, sortable columns) ", padding=4)
    sub_frame.pack(fill="both", expand=True, padx=8, pady=2)

    sub_toolbar = ttk.Frame(sub_frame)
    sub_toolbar.pack(fill="x", pady=(0, 4))

    ttk.Label(sub_toolbar, text="Voice:").pack(side="left", padx=(2, 2))
    sub_voice_combo = ttk.Combobox(sub_toolbar, width=22, state="readonly")
    sub_voice_combo.pack(side="left", padx=2)
    sub_voice_combo.bind("<Return>", lambda e: play_sub_voice_preview())

    def update_tab1_voices_dropdown():
        cat, vmap = get_all_available_voices(lang_combo.get().strip())
        sub_voice_combo['values'] = cat
        if cat and not sub_voice_combo.get():
            sub_voice_combo.set(cat[0])

    def assign_voice_to_selected_subtitles():
        sel = sub_tree.selection()
        if not sel:
            messagebox.showinfo("Selection", "Select at least one subtitle line (Ctrl/Shift selection supported).")
            return
        chosen = sub_voice_combo.get()
        if not chosen:
            messagebox.showinfo("Voice", "Please choose a voice from the dropdown list.")
            return

        sub_dict = {str(s["id"]): s for s in dub_state["data"].get("subtitles", [])}
        for item_id in sel:
            row_id_val = str(sub_tree.set(item_id, "id"))
            if row_id_val in sub_dict:
                sub_dict[row_id_val]["assigned_voice"] = chosen
                sub_dict[row_id_val]["voice_override"] = True
            sub_tree.set(item_id, "voice", chosen)

        record_voice_usage(chosen)
        update_tab1_voices_dropdown()
        update_spk_voices_dropdown()
        sub_voice_combo.set(chosen)
        save_project(dub_state["data"], dub_state["proj_file"])
        log(f"[Subtitles] Voice '{chosen}' assigned to {len(sel)} subtitle lines.")

    def create_profile_from_selected_subtitles():
        sel = sub_tree.selection()
        if not sel:
            messagebox.showinfo("Selection", "Select 2-10 subtitle lines (Ctrl/Shift) of the same character first.")
            return

        chosen_voice = sub_voice_combo.get().strip()
        sub_dict = {str(s["id"]): s for s in dub_state["data"].get("subtitles", [])}
        selected_segs = []
        for item_id in sel:
            row_id_val = str(sub_tree.set(item_id, "id"))
            if row_id_val in sub_dict:
                selected_segs.append(sub_dict[row_id_val])

        if not selected_segs:
            return
        if not chosen_voice:
            chosen_voice = selected_segs[0].get("assigned_voice") or "⚡ Supertonic [M1]"
        else:
            record_voice_usage(chosen_voice)
            update_tab1_voices_dropdown()
            update_spk_voices_dropdown()
            sub_voice_combo.set(chosen_voice)

        v_path = dub_state["data"].get("video_path") or video_entry.get().strip()
        speech_audio = dub_state["data"].get("vocals_audio") or dub_state["data"].get("extracted_audio")
        use_sep = sep_var.get()

        def worker():
            try:
                pname, dur_sec = run_job(
                    "profile", log, video_path=v_path, selected_segments=selected_segs,
                    target_voice_str=chosen_voice, speech_audio_path=speech_audio, use_separation=use_sep
                )
                for s in selected_segs:
                    s["speaker"] = pname
                    s["assigned_voice"] = chosen_voice
                save_project(dub_state["data"], dub_state["proj_file"])
                root.after(0, refresh_profiles_table)
                root.after(0, refresh_subtitle_table)
                root.after(0, lambda: messagebox.showinfo(
                    "Voice Profile Created",
                    f"Profile '{pname}' ({dur_sec:.1f}s) saved to speaker_profiles/ -> {chosen_voice}\n\n"
                    "Click '🔄 Apply Profiles Now' to auto-detect this voice in the current video, "
                    "or run Analyze on any other episode!"
                ))
            except Exception as exc:
                log(f"[Profiles Error] {exc}")
                root.after(0, lambda: messagebox.showerror("Profile Error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def reset_selected_subtitles_voice():
        sel = sub_tree.selection()
        if not sel:
            sel = sub_tree.get_children()

        speakers = dub_state["data"].get("speakers", {})
        sub_dict = {str(s["id"]): s for s in dub_state["data"].get("subtitles", [])}

        for item_id in sel:
            row_id_val = str(sub_tree.set(item_id, "id"))
            if row_id_val in sub_dict:
                sub = sub_dict[row_id_val]
                spk = sub.get("speaker", "Speaker_01")
                spk_data = speakers.get(spk, {})
                if spk_data.get("is_profile") and spk_data.get("assigned_voice"):
                    v_label = spk_data["assigned_voice"]
                elif spk_data.get("custom_voice_path"):
                    v_label = f"🧬 [Klon] {os.path.basename(spk_data['custom_voice_path'])}"
                elif spk_data.get("supertonic_voice"):
                    v_label = f"⚡ Supertonic [{spk_data['supertonic_voice']}]"
                else:
                    v_label = "⚡ Supertonic [M1]"
                sub["assigned_voice"] = v_label
                sub.pop("voice_override", None)
                sub_tree.set(item_id, "voice", v_label)

        save_project(dub_state["data"], dub_state["proj_file"])
        log(f"[Subtitles] Lines reset to character default voices ({len(sel)} lines).")

    def play_sub_voice_preview():
        chosen = sub_voice_combo.get()
        if not chosen:
            messagebox.showinfo("Voice", "Please select a voice from the dropdown list.")
            return
        preview_voice(chosen)

    ttk.Button(sub_toolbar, text="▶ Test", width=6, command=play_sub_voice_preview).pack(side="left", padx=2)
    ttk.Button(sub_toolbar, text="✓ Apply Voice", style="Accent.TButton", command=assign_voice_to_selected_subtitles).pack(side="left", padx=2)

    ttk.Separator(sub_toolbar, orient="vertical").pack(side="left", fill="y", padx=6, pady=2)
    ttk.Label(sub_toolbar, text="Char:").pack(side="left", padx=(0, 2))
    sub_speaker_combo = ttk.Combobox(sub_toolbar, width=15, state="readonly")
    sub_speaker_combo.pack(side="left", padx=2)

    def update_sub_speakers_dropdown():
        names = sorted(dub_state["data"].get("speakers", {}).keys())
        cur = sub_speaker_combo.get()
        sub_speaker_combo["values"] = names
        if cur in names:
            sub_speaker_combo.set(cur)
        elif names:
            sub_speaker_combo.set(names[0])
        else:
            sub_speaker_combo.set("")

    def assign_selected_subtitles_to_character():
        sel = sub_tree.selection()
        if not sel:
            messagebox.showinfo("Selection", "Select at least one subtitle line (Ctrl/Shift selection supported).")
            return
        target_spk = sub_speaker_combo.get().strip()
        if not target_spk:
            messagebox.showinfo("Character", "Please select a character from the dropdown list.")
            return
        row_ids = [str(sub_tree.set(item_id, "id")) for item_id in sel]
        try:
            moved = assign_subtitles_to_speaker(
                dub_state["data"].get("subtitles", []),
                dub_state["data"].get("speakers", {}),
                row_ids,
                target_spk,
            )
        except ValueError as exc:
            messagebox.showwarning("Assign Character", str(exc))
            return

        dub_state["data"]["steps_completed"]["final_export"] = False
        save_project(dub_state["data"], dub_state["proj_file"])
        refresh_speaker_table()
        refresh_subtitle_table()
        log(f"[Subtitles] Assigned {moved} line(s) to character '{target_spk}'.")

    ttk.Button(sub_toolbar, text="✓ Set Char", style="Accent.TButton", command=assign_selected_subtitles_to_character).pack(side="left", padx=2)
    ttk.Separator(sub_toolbar, orient="vertical").pack(side="left", fill="y", padx=6, pady=2)

    ttk.Button(sub_toolbar, text="🎭 Profile", command=create_profile_from_selected_subtitles).pack(side="left", padx=2)
    ttk.Button(sub_toolbar, text="↺ Reset", command=reset_selected_subtitles_voice).pack(side="left", padx=2)
    def toggle_redub():
        if dub_btn.instate(["disabled"]):
            return
        selected = set(sub_tree.selection())
        lines = [s for s in dub_state["data"].get("subtitles", []) if str(s["id"]) in selected]
        if not lines:
            messagebox.showinfo("Redub", "Select one or more subtitle rows first.")
            return
        pending = not all(s.get("regenerate_dub") for s in lines)
        for line in lines:
            line["regenerate_dub"] = pending
        save_project(dub_state["data"], dub_state["proj_file"])
        for line in lines:
            sub_tree.set(str(line["id"]), "redub", "✓" if pending else "")
        action = "Queued for the next dub" if pending else "Removed from the redub queue"
        log(f"[Redub] {action}: {len(lines)} row(s).")

    ttk.Button(sub_toolbar, text="Toggle Redub", command=toggle_redub).pack(side="left", padx=2)
    update_sub_speakers_dropdown()

    sub_columns = ("id", "redub", "time", "speaker", "voice", "text")
    sub_tree = ttk.Treeview(sub_frame, columns=sub_columns, show="headings", height=5, selectmode="extended")

    sub_tree.heading("id", text="#", command=lambda: sort_treeview(sub_tree, "id", sub_tree_sort_state))
    sub_tree.heading("redub", text="Redub")
    sub_tree.heading("time", text="Timing", command=lambda: sort_treeview(sub_tree, "time", sub_tree_sort_state))
    sub_tree.heading("speaker", text="Character (? = review)", command=lambda: sort_treeview(sub_tree, "speaker", sub_tree_sort_state))
    sub_tree.heading("voice", text="Assigned Voice", command=lambda: sort_treeview(sub_tree, "voice", sub_tree_sort_state))
    sub_tree.heading("text", text="Subtitle Text", command=lambda: sort_treeview(sub_tree, "text", sub_tree_sort_state))

    sub_tree.column("id", width=45, anchor="center")
    sub_tree.column("redub", width=60, anchor="center", stretch=False)
    sub_tree.column("time", width=180, anchor="center")
    sub_tree.column("speaker", width=145, anchor="center")
    sub_tree.column("voice", width=220, anchor="w")
    sub_tree.column("text", width=420, anchor="w")

    sub_tree.pack(side="left", fill="both", expand=True)
    sub_scroll = ttk.Scrollbar(sub_frame, orient="vertical", command=sub_tree.yview)
    sub_tree.configure(yscrollcommand=sub_scroll.set)
    sub_scroll.pack(side="right", fill="y")

    sub_tree.bind("<Control-a>", lambda e: sub_tree.selection_set(sub_tree.get_children()))
    sub_tree.bind("<Double-1>", lambda e: assign_voice_to_selected_subtitles())

    def refresh_subtitle_table():
        for r in sub_tree.get_children():
            sub_tree.delete(r)

        speakers = dub_state["data"].get("speakers", {})
        subtitles = dub_state["data"].get("subtitles", [])

        default_engine, _ = selected_engines()
        for s in subtitles:
            sid = s.get("id", 1)
            spk = s.get("speaker", "Speaker_01")
            assigned_v = s.get("assigned_voice")

            # Ak replika nemá explicitne priradený hlas, získa predvolený hlas svojej postavy
            if not assigned_v:
                spk_data = speakers.get(spk, {})
                if spk_data.get("custom_voice_path"):
                    assigned_v = f"🧬 [Klon] {os.path.basename(spk_data['custom_voice_path'])}"
                elif spk_data.get("supertonic_voice"):
                    assigned_v = f"⚡ Supertonic [{spk_data['supertonic_voice']}]"
                else:
                    assigned_v = "⚡ Supertonic [M1]"
            if default_engine != "supertonic" and not s.get("voice_override") and not speakers.get(spk, {}).get("is_profile"):
                st_voice = speakers.get(spk, {}).get("supertonic_voice") or "M1"
                if assigned_v == f"⚡ Supertonic [{st_voice}]":
                    assigned_v = engine_var.get()

            time_str = f"{format_timestamp_srt(s['start'])} --> {format_timestamp_srt(s['end'])}"
            display_name = f"? {spk}" if s.get("speaker_uncertain") else spk
            mark = "✓" if s.get("regenerate_dub") else ""
            sub_tree.insert("", tk.END, iid=str(sid), values=(sid, mark, time_str, display_name, assigned_v, s.get("text", "")))

    def clear_redub_mark(project, sid):
        if dub_state["data"] is project and sub_tree.exists(sid):
            sub_tree.set(sid, "redub", "")

    def on_default_engine_change(event=None):
        if engine_var.get() in CLONE_ENGINES:
            clone_var.set(engine_var.get())
        refresh_speaker_table()
        refresh_subtitle_table()

    engine_combo.bind("<<ComboboxSelected>>", on_default_engine_change)
    clone_combo.bind("<<ComboboxSelected>>", lambda e: [refresh_speaker_table(), refresh_subtitle_table()])
    lang_combo.bind("<<ComboboxSelected>>", lambda e: [update_engine_options(), update_tab1_voices_dropdown(), update_spk_voices_dropdown(), refresh_speaker_table(), refresh_subtitle_table()])

    def init_project_state(video_path):
        folders, proj_file = create_project_structure(video_path)
        dub_state["video_path"] = video_path
        dub_state["folders"] = folders
        dub_state["proj_file"] = proj_file
        dub_state["data"] = load_or_init_project(video_path, proj_file)
        refresh_speaker_table()
        refresh_subtitle_table()
        log(f"[Project] Directory: {folders['root']}")

    # ==========================================================================
    # LOGIKA PRE TAB 1 (VIDEO DUBBING & DÁVKOVÝ DABING)
    # ==========================================================================
    def find_matching_subtitle(video_path, target_lang="cs"):
        """
        Searches for a subtitle file (.srt/.ass) associated with the given video:
        1. With target language suffix: e.g. video.en.srt / video.cs.srt / video.ja.srt
        2. Exact match: video.srt / video.ass
        3. Any language suffix: video.*.srt / video.*.ass (e.g. video.en.srt)
        """
        folder = os.path.dirname(os.path.abspath(video_path))
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        sub_exts = ('.srt', '.ass')
        
        # 1. Presná zhoda s cieľovým jazykom
        lang_code = target_lang.split()[0].lower() if target_lang else "cs"
        for ext in sub_exts:
            p = os.path.join(folder, f"{base_name}.{lang_code}{ext}")
            if os.path.exists(p):
                return p
                
        # 2. Presná zhoda s kmeňom videa
        for ext in sub_exts:
            p = os.path.join(folder, f"{base_name}{ext}")
            if os.path.exists(p):
                return p

        # 3. Zhoda s bodkou a akýmkoľvek jazykom (napr. video.en.srt)
        prefix = base_name.lower() + "."
        candidates = []
        try:
            for f in os.listdir(folder):
                if f.lower().startswith(prefix):
                    for ext in sub_exts:
                        if f.lower().endswith(ext):
                            candidates.append(os.path.join(folder, f))
        except Exception:
            pass
            
        if candidates:
            return candidates[0]
            
        return None

    def iter_dubbing_inputs(folder_path, recursive=False, include_audio=False):
        folder = Path(folder_path).resolve()
        extensions = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv", ".flv"}
        if include_audio:
            extensions.update((".wav", ".mp3"))
        candidates = folder.rglob("*") if recursive else folder.glob("*")
        for path in sorted(candidates):
            if (path.suffix.lower() in extensions and "_dubbed_" not in path.name.lower()
                    and path.is_file() and path.resolve().is_relative_to(folder)):
                yield str(path)

    def refresh_video_list():
        video_entry["values"] = tuple(iter_dubbing_inputs(SCRIPT_DIR, recursive_scan_var.get(), include_audio=True))

    def scan_directory_for_video_pairs(folder_path, target_lang="cs"):
        """
        Finds all video files in a folder that have an existing matching .srt/.ass subtitle file.
        Ignores already dubbed videos.
        """
        pairs = []
        folder = Path(folder_path).resolve()
        for full_vid_path in iter_dubbing_inputs(folder, recursive_scan_var.get()):
            sub_path = find_matching_subtitle(full_vid_path, target_lang=target_lang)
            if sub_path and Path(sub_path).resolve().is_relative_to(folder):
                pairs.append((full_vid_path, sub_path))
        return pairs

    def process_analyze(v_path, settings, srt_p=None, is_batch=False, force_re=False):
        try:
            if not os.path.exists(v_path):
                if not is_batch:
                    messagebox.showerror("Error", "Video file does not exist!")
                log(f"[Error] Video file does not exist: {v_path}")
                return False
            
            init_project_state(v_path)
            if not is_batch:
                dub_state["cancel_requested"] = False
                analyze_btn.config(state="disabled")
                dub_btn.config(state="disabled")
                batch_dub_btn.config(state="disabled")
                cancel_btn.config(state="normal")

            prog_var.config(value=10)

            if dub_state["cancel_requested"]:
                return False

            project = dub_state["data"]
            reuse_batch = is_batch and not force_re and has_saved_cast(project)
            src_audio_idx = project.get("source_audio_index") if reuse_batch else None
            if src_audio_idx is None and reuse_batch:
                src_audio_idx = project.get("extracted_audio_stream_index")
            if src_audio_idx is None:
                src_audio_idx = get_selected_audio_track_index(v_path, is_batch=is_batch)
            dub_state["data"]["source_audio_index"] = src_audio_idx
            prev_idx = dub_state["data"].get("extracted_audio_stream_index")

            extracted_audio = os.path.join(dub_state["folders"]["audio"], "extracted_audio.wav")
            track_changed = (prev_idx is not None and prev_idx != src_audio_idx)
            if not os.path.exists(extracted_audio) or track_changed:
                log(f"[Audio] Extracting audio track #{src_audio_idx}...")
                extract_audio_from_video(v_path, extracted_audio, audio_stream_index=src_audio_idx)
                if track_changed:
                    for sep_f in ("vocals.wav", "bgm.wav"):
                        sp = os.path.join(dub_state["folders"]["separation"], sep_f)
                        if os.path.exists(sp):
                            try:
                                os.remove(sp)
                            except Exception:
                                pass
                    for aux_f in ("diarization_center.wav", "diarization_enhanced.wav"):
                        ap = os.path.join(dub_state["folders"]["audio"], aux_f)
                        if os.path.exists(ap):
                            try:
                                os.remove(ap)
                            except Exception:
                                pass
            dub_state["data"]["extracted_audio_stream_index"] = src_audio_idx
            dub_state["data"]["extracted_audio"] = extracted_audio

            if dub_state["cancel_requested"]:
                return False

            use_sep = settings["separate"]
            dub_state["data"]["use_separation"] = use_sep
            speech_audio = extracted_audio

            if use_sep:
                vocals_path = os.path.join(dub_state["folders"]["separation"], "vocals.wav")
                bgm_path = os.path.join(dub_state["folders"]["separation"], "bgm.wav")
                if not (os.path.exists(vocals_path) and os.path.exists(bgm_path)):
                    prog_var.config(value=25)
                    separate_sources(extracted_audio, dub_state["folders"]["separation"], log_cb=log)
                speech_audio = vocals_path
                dub_state["data"]["vocals_audio"] = vocals_path
                dub_state["data"]["bgm_audio"] = bgm_path

            if dub_state["cancel_requested"]:
                return False

            prog_var.config(value=50)
            m = mode_var.get()
            dub_state["data"]["mode"] = m
            
            if m == "EXISTING_SRT" or is_batch:
                actual_srt = srt_p if srt_p else sub_entry.get().strip()
                if not (actual_srt and os.path.exists(actual_srt)):
                    if not is_batch:
                        ans = messagebox.askyesno(
                            "Subtitles Missing",
                            "No subtitle (.srt) file was specified.\n\n"
                            "Would you like to automatically transcribe dialogue from the video using Whisper now?"
                        )
                        if ans:
                            log("[STT] Auto-transcribing dialogue with Whisper...")
                            segments = run_job("transcribe", log, audio=speech_audio)
                            srt_lines = whisper_srt_lines(segments)
                            base_name = os.path.splitext(os.path.basename(v_path))[0]
                            auto_srt = os.path.join(dub_state["folders"]["subtitles"], f"{base_name}_whisper.srt")
                            with open(auto_srt, "w", encoding="utf-8") as f:
                                f.write("\n".join(srt_lines) + "\n")
                            sub_entry.delete(0, tk.END)
                            sub_entry.insert(0, auto_srt)
                            dub_state["data"]["sub_path"] = auto_srt
                            dub_state["data"]["subtitles"] = segments
                        else:
                            log(f"[Error] Subtitle file not found: {actual_srt}")
                            return False
                    else:
                        log(f"[Error] Subtitle file not found: {actual_srt}")
                        return False
                else:
                    log(f"[Subtitles] Loading subtitles: {os.path.basename(actual_srt)}...")
                    segments = parse_srt_file(actual_srt)
                    dub_state["data"]["sub_path"] = actual_srt
            else:
                log("[STT] Transcribing speech to text with Whisper...")
                segments = run_job("transcribe", log, audio=speech_audio)

            if dub_state["cancel_requested"]:
                return False

            if not segments:
                raise ValueError("No subtitle lines were found. Saved voice assignments were left unchanged.")
            previous = project.get("subtitles", [])
            reuse = reuse_batch
            if (not is_batch and not force_re and not track_changed
                    and project["steps_completed"].get("diarization") and project.get("speakers")):
                reuse = matches_diarization_settings(project, settings)
                if settings["max_speakers"] is None:
                    reuse = reuse and len(previous) == len(segments) and all(
                        (old["start"], old["end"]) == (new["start"], new["end"])
                        for old, new in zip(previous, segments))
            if reuse:
                speakers = project["speakers"]
                log(f"[Analysis] Reusing saved voices for {len(speakers)} characters. Diarization skipped.")
                segments = sync_subtitles_with_disk(previous, segments, speakers)
                prog_var.config(value=80)
            else:
                center_wav = os.path.join(dub_state["folders"]["audio"], "diarization_center.wav")
                extracted_center = center_wav
                if not os.path.exists(center_wav):
                    extracted_center = extract_center_channel_for_diarization(
                        v_path, center_wav, audio_stream_index=src_audio_idx, log_cb=log)
                diarization_audio = extracted_center if extracted_center and os.path.exists(extracted_center) else speech_audio
                project["diarization_source"] = diarization_audio
                if settings["clean_speech"]:
                    enhanced_wav = os.path.join(dub_state["folders"]["audio"], "diarization_enhanced.wav")
                    diarization_audio = run_job("enhance", log, input_wav=diarization_audio, output_wav=enhanced_wav)
                project["diarization_audio"] = diarization_audio
                if dub_state["cancel_requested"]:
                    return False
                segments, speakers = analyze_characters(
                    diarization_audio, segments, settings, dub_state["folders"]["speakers"])
                if any(s.get("regenerate_dub") or s.get("dub_take") for s in previous):
                    sync_dub_requests(previous, segments)
                prog_var.config(value=80)

                if dub_state["cancel_requested"]:
                    return False

                dub_state["data"]["diarization_settings"] = settings
                dub_state["data"]["steps_completed"]["diarization"] = True
                dub_state["data"]["steps_completed"]["final_export"] = False

            dub_state["data"]["subtitles"] = segments
            dub_state["data"]["speakers"] = speakers

            save_project(dub_state["data"], dub_state["proj_file"])
            root.after(0, refresh_speaker_table)
            root.after(0, refresh_subtitle_table)
            prog_var.config(value=100)
            log(f"[Success] Analysis ready. Characters: {len(speakers)}, Subtitle lines: {len(segments)}.")
            return True

        except Exception as e:
            log(f"[ANALYSIS ERROR] {str(e)}")
            if not is_batch:
                messagebox.showerror("Error", f"Error during character analysis:\n{str(e)}")
            return False
        finally:
            if not is_batch:
                analyze_btn.config(state="normal")
                dub_btn.config(state="normal")
                batch_dub_btn.config(state="normal")
                cancel_btn.config(state="disabled")

    def process_dub(engine_selection, is_batch=False, verify=False, check_only=False):
        """In check-only mode return None for a cache miss, False for a job failure."""
        tts_engine = None
        try:
            if not dub_state["data"].get("speakers"):
                if not is_batch:
                    messagebox.showwarning("Notice", "Please run Step 1 (Analysis) first.")
                return False

            if not is_batch:
                analyze_btn.config(state="disabled")
                dub_btn.config(state="disabled")
                batch_dub_btn.config(state="disabled")
                cancel_btn.config(state="normal")
                dub_state["cancel_requested"] = False

            tgt_lang, dub_engine, clone_engine, higgs_precision = engine_selection
            validate_tts_language(dub_engine, tgt_lang)
            validate_tts_language(clone_engine, tgt_lang)
            dub_state["data"]["target_lang"] = tgt_lang

            # Automatically check and sync with changes in the .srt file on disk
            actual_srt = dub_state["data"].get("sub_path")
            if not is_batch:
                actual_srt = sub_entry.get().strip() or actual_srt
            subtitle_mtime = os.path.getmtime(actual_srt) if actual_srt and os.path.isfile(actual_srt) else None
            if not is_batch and subtitle_mtime is not None:
                disk_segments = parse_srt_file(actual_srt)
                dub_state["data"]["subtitles"] = sync_subtitles_with_disk(
                    dub_state["data"].get("subtitles", []),
                    disk_segments,
                    dub_state["data"].get("speakers", {})
                )
                save_project(dub_state["data"], dub_state["proj_file"])
                root.after(0, refresh_subtitle_table)

            raw_subtitles = dub_state["data"].get("subtitles", [])
            spks_map = dub_state["data"].get("speakers", {})
            voice_catalog = scan_voices_directory()
            resolved_subtitles = []
            for item in raw_subtitles:
                active, voice, ref = resolve_voice_for_subtitle(
                    item.get("assigned_voice"), item["speaker"], dub_state, lang_code=tgt_lang,
                    default_engine=dub_engine, clone_engine=clone_engine,
                    voice_override=item.get("voice_override", False), voices=voice_catalog,
                )
                if ref and active in ("higgs", "chatterbox"):
                    ref = validate_dubbing_reference(ref, dub_state)
                resolved_subtitles.append({**item, "synthesis_voice": (active, voice, ref), "_sources": [item]})
            subtitles = merge_continuous_subtitles(resolved_subtitles, max_gap=0.40, speakers=spks_map)

            # Clean legacy index-based audio chunks (hash-based chunks are preserved)
            gen_dir = dub_state["folders"]["generated"]
            if not check_only and os.path.exists(gen_dir):
                _valid_keys = set()
                for _s in subtitles:
                    _valid_keys.add(_s.get("audio_chunk_key", ""))
                for f in os.listdir(gen_dir):
                    m = re.match(r'^(?:raw|sub)_(\d{5})\.(?:wav|txt)$', f)
                    if m:
                        sub_num = int(m.group(1))
                        if sub_num > len(subtitles):
                            try:
                                os.remove(os.path.join(gen_dir, f))
                            except Exception:
                                pass

            total_subs = len(subtitles)
            if check_only and not total_subs:
                raise RuntimeError("No saved subtitle blocks available for verification.")
            generated_items = []
            cached_lines_count = 0
            new_lines_count = 0

            for idx, item in enumerate(subtitles):
                if dub_state["cancel_requested"]:
                    log("[Dubbing] Dubbing cancelled by user.")
                    return False

                sub_id = item["id"]
                spk = item["speaker"]
                text = " ".join(item["text"].replace('\r', ' ').replace('\n', ' ').split())
                
                allocated_time = max(0.6, item["end"] - item["start"])
                for nxt_idx in range(idx + 1, min(idx + 5, total_subs)):
                    nxt = subtitles[nxt_idx]
                    if nxt["speaker"] == spk:
                        if nxt["start"] > item["start"]:
                            allocated_time = min(allocated_time, max(0.5, nxt["start"] - item["start"] - 0.04))
                        break

                # Resolve TTS engine and voice for this specific subtitle line
                act_engine, act_voice, act_ref_wav = item["synthesis_voice"]

                # Stable content-hash chunk naming (prevents line deletions from causing cascade re-generation)
                import hashlib as _hashlib
                _voice_key = act_voice or os.path.basename(act_ref_wav or "")
                if act_engine in ("higgs", "chatterbox"):
                    if act_ref_wav:
                        reference = Path(act_ref_wav)
                        _voice_key = f"{reference}:{reference.stat().st_mtime_ns}"
                        transcript = reference.with_suffix(".txt")
                        if act_engine == "higgs" and transcript.is_file():
                            _voice_key += f":{transcript.stat().st_mtime_ns}"
                    else:
                        _voice_key = "default"
                    cache_engine = tts_cache_engine(act_engine, higgs_precision)
                    cache_sig = f"[{cache_engine}:{tgt_lang}:{_voice_key}:{allocated_time:.6f}]\n{text}".strip()
                else:
                    cache_sig = f"[{act_engine}:{_voice_key}]\n{text}".strip()
                # Never overwrite the shared cache for another occurrence of the same words.
                sources = item["_sources"]
                redub = any(s.get("regenerate_dub") for s in sources)
                take = uuid.uuid4().hex if redub else item.get("dub_take")
                if take:
                    cache_sig = f"take={take}\n{cache_sig}"
                _chunk_hash = _hashlib.md5(cache_sig.encode("utf-8")).hexdigest()[:12]
                # Backward compatibility: reuse legacy sub_{sub_id} audio chunk if identical
                _old_key = item.get("audio_chunk_key", f"sub_{sub_id:05d}")
                raw_wav = os.path.join(dub_state["folders"]["generated"], f"raw_{_chunk_hash}.wav")
                final_gen_wav = os.path.join(dub_state["folders"]["generated"], f"sub_{_chunk_hash}.wav")
                sub_txt = os.path.join(dub_state["folders"]["generated"], f"sub_{_chunk_hash}.txt")
                # Backward compatibility: check legacy sub_{sub_id} files
                _old_wav = os.path.join(dub_state["folders"]["generated"], f"{_old_key}.wav")
                _old_txt = os.path.join(dub_state["folders"]["generated"], f"{_old_key}.txt")
                if check_only and not take and not os.path.exists(final_gen_wav) and os.path.isfile(_old_wav):
                    final_gen_wav, sub_txt = _old_wav, _old_txt
                elif not take and not os.path.exists(final_gen_wav) and os.path.exists(_old_wav):
                    try:
                        import shutil as _shutil
                        _shutil.copy2(_old_wav, final_gen_wav)
                        if os.path.exists(_old_txt):
                            _shutil.copy2(_old_txt, sub_txt)
                    except Exception:
                        pass
                cache_valid = False

                if not redub and os.path.exists(final_gen_wav) and os.path.getsize(final_gen_wav) > 100 and os.path.exists(sub_txt):
                    try:
                        with open(sub_txt, "r", encoding="utf-8-sig") as f:
                            if f.read().strip() == cache_sig:
                                problem = dub_audio_problem(final_gen_wav, text, fitted=True)
                                if verify and not problem and os.path.isfile(raw_wav):
                                    problem = dub_audio_problem(raw_wav, text)
                                    if problem:
                                        problem = f"raw recording: {problem}"
                                cache_valid = problem is None
                                if problem:
                                    log(f"[Synthesis] Ignoring cached block {sub_id}: {problem}.")
                    except Exception:
                        cache_valid = False

                if cache_valid:
                    cached_lines_count += 1
                else:
                    if check_only:
                        log(f"[Check] Missing, outdated or invalid recording for rows {sources[0]['id']}–{sources[-1]['id']}. Checking all blocks during repair.")
                        return None
                    if tts_engine is None:
                        tts_engine = DynamicDubbingEngine(target_lang=tgt_lang, engine_type=dub_engine, state=dub_state)
                    new_lines_count += 1
                    log(f"[Synthesis ({act_engine})] ({idx+1}/{total_subs}) [{spk} | {act_voice or os.path.basename(act_ref_wav or '')}] '{text[:35]}...'")
                    
                    for attempt in range(1, 4):
                        if dub_state["cancel_requested"]:
                            return False
                        _, persona_eq = tts_engine.generate_speech(
                            text=text, spk_id=spk, ref_voice_wav=act_ref_wav,
                            output_wav_path=raw_wav, target_duration=allocated_time,
                            log_cb=log, explicit_voice=act_voice, explicit_engine=act_engine,
                            higgs_precision=higgs_precision,
                        )
                        problem = dub_audio_problem(raw_wav, text)
                        if not problem:
                            fit_audio_strictly_to_slot(raw_wav, final_gen_wav, allocated_time, eq_persona=persona_eq)
                            problem = dub_audio_problem(final_gen_wav, text, fitted=True)
                        if not problem:
                            break
                        log(f"[Synthesis] Rejected block {sub_id}, attempt {attempt}/3: {problem}.")
                    else:
                        raise RuntimeError(
                            f"Invalid audio for subtitle rows {sources[0]['id']}–{sources[-1]['id']} "
                            f"after 3 attempts: {problem}."
                        )

                    with open(sub_txt, "w", encoding="utf-8") as f:
                        f.write(cache_sig + "\n")
                    if redub:
                        # The first cue identifies the cached take for the entire merged block.
                        sources[0]["dub_take"] = take
                        marked = [s for s in sources if s.get("regenerate_dub")]
                        for source in marked:
                            source["regenerate_dub"] = False
                        dub_state["data"]["steps_completed"]["final_export"] = False
                        save_project(dub_state["data"], dub_state["proj_file"])
                        for source in marked:
                            root.after(0, clear_redub_mark, dub_state["data"], str(source["id"]))
                        log(f"[Redub] Replaced audio for subtitle rows {sources[0]['id']}–{sources[-1]['id']}.")

                item["final_audio"] = final_gen_wav
                item["audio_chunk_key"] = f"sub_{_chunk_hash}"
                item["actual_start"] = item["start"]
                generated_items.append(item)
                prog_var.config(value=int((idx + 1) / max(1, total_subs) * 75))

            if check_only:
                log(f"[Check] All {cached_lines_count} cached blocks passed. Keeping the existing export.")
                prog_var.config(value=100)
                return True
            log(f"[Synthesis] Done: {cached_lines_count} lines loaded from cache, {new_lines_count} newly synthesized.")
            if tts_engine is not None:
                tts_engine.unload_model()
                tts_engine = None

            if dub_state["cancel_requested"]:
                log("[Dubbing] Dubbing was cancelled by user.")
                return False

            v_path = dub_state["video_path"]
            src_audio_idx = dub_state["data"]["source_audio_index"] if is_batch else get_selected_audio_track_index(v_path)
            dub_state["data"]["source_audio_index"] = src_audio_idx
            prev_idx = dub_state["data"].get("extracted_audio_stream_index")
            if prev_idx is not None and prev_idx != src_audio_idx:
                extracted_audio = os.path.join(dub_state["folders"]["audio"], "extracted_audio.wav")
                log(f"[Audio] Re-extracting source audio track #{src_audio_idx}...")
                extract_audio_from_video(v_path, extracted_audio, audio_stream_index=src_audio_idx)
                dub_state["data"]["extracted_audio"] = extracted_audio
                if sep_var.get():
                    separate_sources(extracted_audio, dub_state["folders"]["separation"], log_cb=log)
                    dub_state["data"]["vocals_audio"] = os.path.join(dub_state["folders"]["separation"], "vocals.wav")
                    dub_state["data"]["bgm_audio"] = os.path.join(dub_state["folders"]["separation"], "bgm.wav")
            dub_state["data"]["extracted_audio_stream_index"] = src_audio_idx

            total_video_dur = get_audio_duration(v_path)
            
            mixed_master_wav = os.path.join(dub_state["folders"]["output"], "final_master_audio.wav")
            orig_audio = dub_state["data"]["extracted_audio"]
            bgm_audio = dub_state["data"].get("bgm_audio", orig_audio)

            d_vol = float(dlg_vol_var.get())
            b_vol = float(bg_vol_var.get())
            duck_val = 0.0

            run_job("mix", log, original=orig_audio, background=bgm_audio,
                    vocals=dub_state["data"].get("vocals_audio"), output=mixed_master_wav,
                    duration=total_video_dur, dlg_vol=d_vol, bg_vol=b_vol, ducking=duck_val,
                    items=[{k: item[k] for k in ("start", "end", "final_audio")}
                           for item in generated_items])

            base_vname = os.path.splitext(os.path.basename(v_path))[0]
            timestamp = int(time.time())
            output_root = Path(SCRIPT_DIR).resolve()
            while True:
                ts_str = time.strftime("%Y%m%d_%H%M%S", time.localtime(timestamp))
                out_video = output_root / f"{base_vname}_dubbed_{tgt_lang}_{ts_str}.mkv"
                if not out_video.exists() and not out_video.is_symlink():
                    break
                timestamp += 1

            src_audio_idx = dub_state["data"].get("source_audio_index", 0)
            keep_dubs = bool(keep_existing_dubs_var.get())
            prev_dub_path = None
            if keep_dubs:
                prev_filename = dub_state["data"].get("dub_export", {}).get("filename")
                if prev_filename:
                    candidate_prev = (output_root / prev_filename).resolve()
                    if candidate_prev.is_relative_to(output_root) and candidate_prev.is_file():
                        prev_dub_path = str(candidate_prev)
            mix_and_export_video(
                v_path,
                mixed_master_wav,
                str(out_video),
                target_lang=tgt_lang,
                source_audio_index=src_audio_idx,
                keep_existing_dubs=keep_dubs,
                extra_dub_source_path=prev_dub_path,
            )

            prog_var.config(value=100)
            dub_state["data"]["steps_completed"]["final_export"] = True
            dub_state["data"]["dub_export"] = {
                "filename": out_video.name, "language": tgt_lang, "engine": dub_engine,
                "clone_model": clone_engine, "subtitle_mtime": subtitle_mtime,
                "higgs_precision": higgs_precision if any(
                    item["synthesis_voice"][0] == "higgs" for item in subtitles
                ) else None,
                "voice_assignments": voice_assignment_signature(dub_state["data"]),
            }
            save_project(dub_state["data"], dub_state["proj_file"])

            log(f"[Done] Video created: {out_video}")
            if not is_batch:
                messagebox.showinfo("Done", f"Dubbing completed!\nOutput file:\n{out_video}")
            return True

        except Exception as e:
            log(f"[DUBBING ERROR] {str(e)}")
            if not is_batch:
                messagebox.showerror("Error", f"Error during dubbing:\n{str(e)}")
            return False
        finally:
            if tts_engine is not None:
                tts_engine.unload_model()
            if not is_batch:
                analyze_btn.config(state="normal")
                dub_btn.config(state="normal")
                batch_dub_btn.config(state="normal")
                cancel_btn.config(state="disabled")

    def whisper_srt_lines(segments):
        return [
            f"{s['id']}\n{format_timestamp_srt(s['start'])} --> {format_timestamp_srt(s['end'])}\n{s['text']}\n"
            for s in segments
        ]

    def task_transcribe_whisper():
        v = video_entry.get().strip()
        if not (v and os.path.exists(v)):
            messagebox.showwarning("Notice", "Please select a valid video/audio file first.")
            return

        init_project_state(v)
        dub_state["cancel_requested"] = False
        analyze_btn.config(state="disabled")
        dub_btn.config(state="disabled")
        batch_dub_btn.config(state="disabled")
        if 'whisper_sub_btn' in locals() or 'whisper_sub_btn' in globals():
            whisper_sub_btn.config(state="disabled")
        cancel_btn.config(state="normal")

        try:
            log("[Whisper] Starting automated subtitle transcription...")
            prog_var.config(value=10)

            src_audio_idx = get_selected_audio_track_index(v, is_batch=False)
            extracted_audio = os.path.join(dub_state["folders"]["audio"], "extracted_audio.wav")
            if not os.path.exists(extracted_audio):
                log(f"[Audio] Extracting audio track #{src_audio_idx} from video...")
                extract_audio_from_video(v, extracted_audio, audio_stream_index=src_audio_idx)
                dub_state["data"]["extracted_audio_stream_index"] = src_audio_idx
            dub_state["data"]["extracted_audio"] = extracted_audio

            if dub_state["cancel_requested"]:
                log("[Whisper] Cancelled by user.")
                return

            vocals_path = os.path.join(dub_state["folders"]["separation"], "vocals.wav")
            speech_audio = vocals_path if os.path.exists(vocals_path) else extracted_audio

            prog_var.config(value=30)
            log(f"[Whisper] Transcribing speech from '{os.path.basename(speech_audio)}' (Medium model)...")

            parsed_segments = run_job("transcribe", log, audio=speech_audio,
                                      cancelled=lambda: dub_state["cancel_requested"])

            if dub_state["cancel_requested"]:
                log("[Whisper] Cancelled by user.")
                return

            if not parsed_segments:
                log("[Whisper] No speech detected in the audio track.")
                messagebox.showinfo("Whisper", "No speech detected in the audio track.")
                return

            srt_lines = whisper_srt_lines(parsed_segments)
            base_name = os.path.splitext(os.path.basename(v))[0]
            srt_out_path = os.path.join(dub_state["folders"]["subtitles"], f"{base_name}_whisper.srt")
            with open(srt_out_path, "w", encoding="utf-8") as f:
                f.write("\n".join(srt_lines) + "\n")

            sub_entry.delete(0, tk.END)
            sub_entry.insert(0, srt_out_path)
            mode_var.set("EXISTING_SRT")
            dub_state["data"]["sub_path"] = srt_out_path
            dub_state["data"]["subtitles"] = parsed_segments
            save_project(dub_state["data"], dub_state["proj_file"])

            root.after(0, refresh_subtitle_table)
            prog_var.config(value=100)
            log(f"[Whisper] Generated {len(parsed_segments)} subtitle lines -> {srt_out_path}")
            messagebox.showinfo("Whisper Subtitles", f"Successfully generated {len(parsed_segments)} subtitle lines!\n\nSaved to:\n{srt_out_path}")

        except Exception as e:
            log(f"[Whisper Error] {e}")
            messagebox.showerror("Whisper Error", f"Failed to transcribe subtitles:\n{e}")
        finally:
            analyze_btn.config(state="normal")
            dub_btn.config(state="normal")
            batch_dub_btn.config(state="normal")
            if 'whisper_sub_btn' in locals() or 'whisper_sub_btn' in globals():
                whisper_sub_btn.config(state="normal")
            cancel_btn.config(state="disabled")

    def task_analyze(settings, force_re):
        v = video_entry.get().strip()
        s = sub_entry.get().strip()
        process_analyze(v, settings, srt_p=s, is_batch=False, force_re=force_re)

    def task_batch_dub(settings, force_re, engine_selection):
        try:
            verify = verify_dubs_var.get()
            verified_count = repaired_count = 0
            v_entry_val = video_entry.get().strip()
            if v_entry_val and os.path.exists(v_entry_val):
                folder_to_scan = os.path.dirname(os.path.abspath(v_entry_val))
            else:
                folder_to_scan = SCRIPT_DIR

            log(f"[Batch] Scanning folder: {folder_to_scan}")
            tgt_lang, default_engine, clone_engine, higgs_precision = engine_selection
            pairs = scan_directory_for_video_pairs(folder_to_scan, target_lang=tgt_lang)

            if not pairs and folder_to_scan != SCRIPT_DIR:
                log(f"[Batch] No videos in {folder_to_scan}, checking script directory: {SCRIPT_DIR}")
                folder_to_scan = SCRIPT_DIR
                pairs = scan_directory_for_video_pairs(folder_to_scan, target_lang=tgt_lang)

            if not pairs:
                log(f"[Batch] No videos with matching subtitles (.srt/.ass) found in '{folder_to_scan}'.")
                messagebox.showinfo(
                    "Batch Dubbing",
                    f"In folder:\n{folder_to_scan}\n\nNo video files found with matching subtitle files (.srt/.ass with identical name or language suffix like video.en.srt)."
                )
                return

            analyze_btn.config(state="disabled")
            dub_btn.config(state="disabled")
            batch_dub_btn.config(state="disabled")
            cancel_btn.config(state="normal")
            dub_state["cancel_requested"] = False

            total_videos = len(pairs)
            log(f"[Batch] Found {total_videos} videos with subtitles queued for processing.")
            for v_f, s_f in pairs:
                log(f"   -> Video: {os.path.basename(v_f)} | Subtitles: {os.path.basename(s_f)}")

            completed_count = 0
            for b_idx, (vid_file, sub_file) in enumerate(pairs):
                if dub_state["cancel_requested"]:
                    log("[Batch] Batch dubbing was interrupted by user.")
                    break

                # Check: if video is already dubbed and .srt is unchanged, skip
                if not verify and not force_re and is_batch_video_up_to_date(
                        vid_file, sub_file, tgt_lang, default_engine, clone_engine, settings, higgs_precision):
                    log(f"[Batch] ({b_idx + 1}/{total_videos}) Video {os.path.basename(vid_file)} already up to date (.srt unchanged). Skipping.")
                    completed_count += 1
                    continue

                log("[Batch] ============================================================")
                log(f"[Batch] ({b_idx + 1}/{total_videos}) STARTING: {os.path.basename(vid_file)}")
                log(f"[Batch] Subtitles: {os.path.basename(sub_file)}")
                log(f"[Dávka] ============================================================")
                
                # Aktualizácia polí v GUI
                root.after(0, lambda v=vid_file, s=sub_file: [
                    video_entry.delete(0, tk.END),
                    video_entry.insert(0, v),
                    sub_entry.delete(0, tk.END),
                    sub_entry.insert(0, s)
                ])

                check_existing = False
                if verify and not force_re:
                    init_project_state(vid_file)
                    reason = batch_export_reason(dub_state["data"], sub_file, tgt_lang, higgs_precision)
                    if reason:
                        log(f"[Check] Export required: {reason}.")
                    else:
                        check_existing = True
                elif verify:
                    log("[Check] Export required: forced character analysis.")

                if check_existing:
                    log(f"[Check] Verifying cached dialogue for {os.path.basename(vid_file)}...")
                    checked = process_dub(engine_selection, is_batch=True, verify=True, check_only=True)
                    if dub_state["cancel_requested"]:
                        break
                    if checked is False:
                        raise RuntimeError(f"Verification failed for {os.path.basename(vid_file)}. See the log for details.")
                    if checked:
                        verified_count += 1
                        completed_count += 1
                        continue
                    # A cancelled repair must not leave the old export marked current.
                    dub_state["data"]["steps_completed"]["final_export"] = False
                    save_project(dub_state["data"], dub_state["proj_file"])

                # Step 1: Character Analysis & Audio Separation
                ok_analyze = process_analyze(vid_file, settings, srt_p=sub_file, is_batch=True, force_re=force_re)
                if dub_state["cancel_requested"]:
                    break
                if not ok_analyze:
                    raise RuntimeError(f"Analysis failed for {os.path.basename(vid_file)}. See the log for details.")

                # Step 2: Speech Synthesis & Video Export
                ok_dub = process_dub(engine_selection, is_batch=True, verify=verify)
                if dub_state["cancel_requested"]:
                    break
                if not ok_dub:
                    raise RuntimeError(f"Dubbing failed for {os.path.basename(vid_file)}. See the log for details.")

                completed_count += 1
                if check_existing:
                    repaired_count += 1
                log(f"[Batch] ({b_idx + 1}/{total_videos}) COMPLETED: {os.path.basename(vid_file)}")

            if dub_state["cancel_requested"]:
                log(f"[Batch] Interrupted on user request. Completed: {completed_count} of {total_videos} videos.")
                messagebox.showinfo("Cancelled", f"Batch processing was cancelled by user.\nCompleted {completed_count} of {total_videos} videos.")
            else:
                summary = f"Completed {completed_count} videos."
                if verify:
                    summary += f"\nExisting exports verified unchanged: {verified_count}\nExisting exports repaired: {repaired_count}"
                log(f"[Batch] {summary}")
                messagebox.showinfo("Batch Dubbing Done", summary)

        except Exception as e:
            log(f"[BATCH ERROR] {str(e)}")
            messagebox.showerror("Batch Error", f"Error during batch processing:\n{str(e)}")
        finally:
            analyze_btn.config(state="normal")
            dub_btn.config(state="normal")
            batch_dub_btn.config(state="normal")
            cancel_btn.config(state="disabled")

    def handle_export_work():
        if not dub_state["data"].get("subtitles"):
            messagebox.showinfo("Info", "Please run character analysis first.")
            return
        fn = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")])
        if fn:
            export_working_file(dub_state["data"]["subtitles"], fn)
            log(f"[Mode B] Exported to: {fn}")
            messagebox.showinfo("Done", f"File saved successfully:\n{fn}")

    def handle_import_work():
        fn = filedialog.askopenfilename(filetypes=[("Text", "*.txt")])
        if fn:
            items = import_working_file(fn)
            if items:
                sync_dub_requests(dub_state["data"].get("subtitles", []), items)
                dub_state["data"]["subtitles"] = items
                save_project(dub_state["data"], dub_state["proj_file"])
                refresh_subtitle_table()
                log(f"[Mode B] Loaded {len(items)} subtitle lines.")
                messagebox.showinfo("Done", f"Loaded {len(items)} edited subtitle lines.")

    # ==========================================================================
    # LOGIKA PRE TAB 2 (TEXT NARRATION / MP3 S VIACHLASOVÝMI FRÁZAMI)
    # ==========================================================================
    # Priradenie tlačidiel
    def reset_project_memory():
        v = video_entry.get().strip()
        if not v:
            messagebox.showinfo("Info", "Zadajte najprv video súbor.")
            return
        proj_dir = os.path.splitext(v)[0] + "_ai_dub"
        proj_f = os.path.join(proj_dir, "project.json")
        if not os.path.exists(proj_f):
            messagebox.showinfo("Info", f"No saved project exists yet for video '{os.path.basename(v)}'.")
            return
        if messagebox.askyesno("Clear Project Cache", f"Are you sure you want to clear saved analysis and settings for video:\n{os.path.basename(v)}?\n\n(On next run, character analysis and voices will be re-analyzed from scratch)"):
            try:
                os.remove(proj_f)
                dub_state["data"] = load_or_init_project(v, proj_f)
                refresh_speaker_table()
                refresh_subtitle_table()
                log(f"[Project] Project cache {os.path.basename(proj_f)} was cleared.")
                messagebox.showinfo("Done", "Project cache was successfully cleared.")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to delete project file: {e}")

    def start_analysis_task(task, *extra):
        settings = analysis_settings()
        force_re = force_reanalyze_var.get()
        force_reanalyze_var.set(False)
        threading.Thread(target=task, args=(settings, force_re, *extra), daemon=True).start()

    reset_proj_btn.config(command=reset_project_memory)
    analyze_btn.config(command=lambda: start_analysis_task(task_analyze))
    dub_btn.config(command=lambda: threading.Thread(
        target=process_dub, args=(synthesis_settings(),), kwargs={"verify": verify_dubs_var.get()}, daemon=True
    ).start())
    batch_dub_btn.config(command=lambda: start_analysis_task(task_batch_dub, synthesis_settings()))
    cancel_btn.config(command=lambda: dub_state.update({"cancel_requested": True}))
    export_work_btn.config(command=handle_export_work)
    import_work_btn.config(command=handle_import_work)


    update_tab1_voices_dropdown()
    update_spk_voices_dropdown()
    root.after_idle(refresh_video_list)

    return {
        "tab_frame": tab_dubbing,
        "update_voices": lambda: [update_tab1_voices_dropdown(), update_spk_voices_dropdown()],
        "refresh_subtitles": refresh_subtitle_table,
        "refresh_speakers": refresh_speaker_table
    }
