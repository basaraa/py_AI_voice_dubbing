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
import subprocess
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import soundfile as sf
import sounddevice as sd

from modules.config import (
    SCRIPT_DIR, VOICES_DIR, SPEAKER_PROFILES_DIR, PROFILES_META_FILE,
    SAMPLE_RATE, DEVICE, SUPERTONIC_MALE_RANKED
)
from modules.audio_utils import (
    run_cmd, clear_vram, format_timestamp_srt, scan_voices_directory,
    get_all_available_voices, resolve_voice_for_subtitle, sort_treeview,
    extract_audio_from_video, separate_sources,
    extract_center_channel_for_diarization, enhance_speech_deepfilternet,
    record_voice_usage,
    get_or_create_reference_transcription, get_audio_duration,
    get_video_audio_tracks, pick_best_source_audio_track, validate_dubbing_reference
)
from modules.diarization import (
    load_speaker_profiles_meta, save_speaker_profiles_meta, _safe_profile_path,
    create_speaker_profile_from_segments, assign_supertonic_voices_to_speakers,
    diarize_segments_direct, build_speakers_dict, generate_speaker_previews,
    get_valid_voice_path, merge_continuous_subtitles
)
from modules.subtitles import (
    parse_srt_file, split_text_into_sentences_list, create_project_structure,
    load_or_init_project, save_project, sync_subtitles_with_disk,
    export_working_file, extract_clean_text_from_srt,
    import_working_file, is_batch_video_up_to_date
)
from modules.mixer import (
    apply_studio_vocal_clarity, fit_audio_strictly_to_slot,
    assemble_dialogue_track_anticollision, create_adaptive_master_mix,
    mix_and_export_video
)
from modules.tts import DynamicDubbingEngine, play_any_voice_sample, validate_tts_language


DEFAULT_DUBBING_ENGINES = {"Supertonic (Local)": "supertonic", "Edge-TTS (Online)": "edge"}
CLONE_ENGINES = {
    "Higgs TTS 3": "higgs",
    "Chatterbox V3": "chatterbox",
    "Chatterbox Czech (Community)": "chatterbox",
    "XTTS-v2": "xtts",
}


def create_tab1_video_dubbing(parent_notebook, root, log_cb=print, prog_var=None, on_voice_added=None):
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
    top_frame = ttk.LabelFrame(tab_dubbing, text=" 1. Input Files & Configuration ", padding=5)
    top_frame.pack(fill="x", padx=10, pady=2)
    top_frame.columnconfigure(0, weight=0)
    top_frame.columnconfigure(1, weight=1)
    top_frame.columnconfigure(2, weight=0)

    ttk.Label(top_frame, text="Video/Audio:").grid(row=0, column=0, sticky="w", padx=(0, 4), pady=2)
    video_entry = ttk.Combobox(top_frame)
    video_entry.grid(row=0, column=1, padx=(2, 4), pady=2, sticky="we")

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
    vid_btn_box.grid(row=0, column=2, padx=(4, 0), pady=2, sticky="w")
    ttk.Button(vid_btn_box, text="Browse...", command=browse_video).pack(side="left")
    ttk.Label(vid_btn_box, text="Track:").pack(side="left", padx=(6, 2))
    audio_track_var = tk.StringVar(value="0: Default")
    audio_track_combo = ttk.Combobox(vid_btn_box, textvariable=audio_track_var, values=["0: Default"], width=24, state="readonly")
    audio_track_combo.pack(side="left", padx=(0, 2))

    mode_var = tk.StringVar(value="EXISTING_SRT")
    ttk.Radiobutton(top_frame, text="Mode A: Existing subtitles in target language (.srt/.ass)", variable=mode_var, value="EXISTING_SRT").grid(row=1, column=1, sticky="w", pady=1)
    ttk.Radiobutton(top_frame, text="Mode B: No subtitles (auto-transcribe for translation)", variable=mode_var, value="NO_SRT").grid(row=2, column=1, sticky="w", pady=1)

    ttk.Label(top_frame, text="Subtitles (.srt):").grid(row=3, column=0, sticky="w", padx=(0, 4), pady=2)
    sub_entry = ttk.Entry(top_frame)
    sub_entry.grid(row=3, column=1, padx=(2, 4), pady=2, sticky="we")

    def browse_sub():
        fn = filedialog.askopenfilename(filetypes=[("Subtitles", "*.srt *.ass")])
        if fn:
            sub_entry.delete(0, tk.END)
            sub_entry.insert(0, fn)

    sub_btn_box = ttk.Frame(top_frame)
    sub_btn_box.grid(row=3, column=2, padx=(4, 0), pady=2, sticky="w")
    ttk.Button(sub_btn_box, text="Browse...", command=browse_sub).pack(side="left")
    whisper_sub_btn = ttk.Button(sub_btn_box, text="🎙 Transcribe with Whisper", command=lambda: threading.Thread(target=task_transcribe_whisper, daemon=True).start())
    whisper_sub_btn.pack(side="left", padx=(4, 0))

    settings_frame = ttk.Frame(top_frame)
    settings_frame.grid(row=4, column=1, columnspan=2, sticky="w", pady=3)

    ttk.Label(settings_frame, text="Default Engine:").pack(side="left", padx=(0, 2))
    engine_var = tk.StringVar(value="Supertonic (Local)")
    engine_combo = ttk.Combobox(settings_frame, textvariable=engine_var, width=29, state="readonly")
    engine_combo.pack(side="left", padx=4)

    sep_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(settings_frame, text="Separate Audio (HTDemucs)", variable=sep_var).pack(side="left", padx=5)

    ttk.Label(settings_frame, text="Language:").pack(side="left", padx=(8, 2))
    lang_combo = ttk.Combobox(settings_frame, values=["cs", "sk", "ja", "en", "de", "pl"], width=5, state="readonly")
    lang_combo.set("cs")
    lang_combo.pack(side="left")

    voice_settings = ttk.Frame(top_frame)
    voice_settings.grid(row=6, column=1, columnspan=2, sticky="w", pady=3)
    ttk.Label(voice_settings, text="Clone Model").pack(side="left")
    clone_var = tk.StringVar(value="Higgs TTS 3")
    clone_combo = ttk.Combobox(voice_settings, textvariable=clone_var, width=36, state="readonly")
    clone_combo.pack(side="left", padx=(4, 12))

    recursive_scan_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(voice_settings, text="Recursive Scan", variable=recursive_scan_var,
                    command=lambda: refresh_video_list()).pack(side="left")

    keep_existing_dubs_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(
        voice_settings,
        text="Add AI dubbing (keep existing)",
        variable=keep_existing_dubs_var,
    ).pack(side="left", padx=(12, 0))

    deepfilter_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(
        voice_settings,
        text="Clean Speech (DeepFilterNet3)",
        variable=deepfilter_var,
    ).pack(side="left", padx=(12, 0))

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

    update_engine_options()

    ttk.Label(settings_frame, text="Gender / F0:").pack(side="left", padx=(8, 2))
    pitch_profile_var = tk.StringVar(value="Asia (China, Japan, Korea)")
    pitch_combo = ttk.Combobox(settings_frame, textvariable=pitch_profile_var, values=["Asia (China, Japan, Korea)", "Western / Europe (US, EU)"], width=25, state="readonly")
    pitch_combo.pack(side="left", padx=2)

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

    ttk.Label(settings_frame, text="Max Characters:").pack(side="left", padx=(10, 2))
    max_spk_spin = ttk.Spinbox(settings_frame, from_=2, to=15, width=4)
    max_spk_spin.set(6)
    max_spk_spin.pack(side="left")

    force_reanalyze_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(settings_frame, text="Force re-analyze characters", variable=force_reanalyze_var).pack(side="left", padx=8)

    vol_frame = ttk.Frame(top_frame)
    vol_frame.grid(row=5, column=1, columnspan=2, sticky="w", pady=(3, 2))

    ttk.Label(vol_frame, text="Dubbing Volume:").pack(side="left", padx=(0, 2))
    dlg_vol_var = tk.DoubleVar(value=0.90)
    dlg_scale = ttk.Scale(vol_frame, from_=0.50, to=1.40, variable=dlg_vol_var, orient="horizontal", length=75)
    dlg_scale.pack(side="left")
    dlg_lbl = ttk.Label(vol_frame, text="90%")
    dlg_lbl.pack(side="left", padx=(2, 10))
    dlg_scale.config(command=lambda v: dlg_lbl.config(text=f"{int(float(v)*100)}%"))

    ttk.Label(vol_frame, text="Background Volume:").pack(side="left", padx=(0, 2))
    bg_vol_var = tk.DoubleVar(value=1.00)
    bg_scale = ttk.Scale(vol_frame, from_=0.50, to=1.40, variable=bg_vol_var, orient="horizontal", length=75)
    bg_scale.pack(side="left")
    bg_lbl = ttk.Label(vol_frame, text="100%")
    bg_lbl.pack(side="left", padx=(2, 10))
    bg_scale.config(command=lambda v: bg_lbl.config(text=f"{int(float(v)*100)}%"))

    ttk.Label(vol_frame, text="Background Ducking:").pack(side="left", padx=(0, 2))
    duck_var = tk.DoubleVar(value=0.0)
    duck_scale = ttk.Scale(vol_frame, from_=0.0, to=0.50, variable=duck_var, orient="horizontal", length=75)
    duck_scale.pack(side="left")
    duck_lbl = ttk.Label(vol_frame, text="0% (Disabled - full background preserved)")
    duck_lbl.pack(side="left", padx=(2, 4))
    duck_scale.config(command=lambda v: duck_lbl.config(text=f"{int(float(v)*100)}%" if float(v) > 0.01 else "0% (Disabled - full background preserved)"))

    # 2. Rámec pre detegované postavy
    mid_frame = ttk.LabelFrame(tab_dubbing, text=" 2. Detected Characters (Default Voices - M1..M5 / F1..F5) ", padding=4)
    mid_frame.pack(fill="x", padx=10, pady=2)

    columns = ("speaker", "duration", "gender", "mode", "voice_ref")
    spk_tree = ttk.Treeview(mid_frame, columns=columns, show="headings", height=3, selectmode="extended")
    
    spk_tree.heading("speaker", text="Character")
    spk_tree.heading("duration", text="Speech Duration")
    spk_tree.heading("gender", text="Gender")
    spk_tree.heading("mode", text="Mode")
    spk_tree.heading("voice_ref", text="Assigned Voice / Sample")

    spk_tree.column("speaker", width=95, anchor="center")
    spk_tree.column("duration", width=85, anchor="center")
    spk_tree.column("gender", width=95, anchor="center")
    spk_tree.column("mode", width=140, anchor="w")
    spk_tree.column("voice_ref", width=380, anchor="w")
    spk_tree.pack(side="left", fill="both", expand=True)

    tree_scroll = ttk.Scrollbar(mid_frame, orient="vertical", command=spk_tree.yview)
    spk_tree.configure(yscrollcommand=tree_scroll.set)
    tree_scroll.pack(side="right", fill="y")

    tbl_btn_frame = ttk.Frame(tab_dubbing)
    tbl_btn_frame.pack(fill="x", padx=10, pady=2)

    def refresh_speaker_table():
        if 'update_spk_voices_dropdown' in locals() or 'update_spk_voices_dropdown' in globals():
            update_spk_voices_dropdown()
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
                    engine = DynamicDubbingEngine(target_lang=lang_combo.get().strip(), engine_type="supertonic")
                    engine.ensure_supertonic_loaded(log_cb=log)
                    style = engine.supertonic_model.get_voice_style(voice_name=v_name)
                    sample_txt = "This is a sample voice for dubbing synthesized with Supertonic."
                    wav, _ = engine.supertonic_model.synthesize(text=sample_txt, voice_style=style, lang=lang_combo.get().strip(), total_steps=8, speed=1.0)
                    engine.supertonic_model.save_audio(wav, test_wav)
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

    ttk.Label(tbl_btn_frame, text="Character Voice:").pack(side="left", padx=(2, 2))
    spk_voice_combo = ttk.Combobox(tbl_btn_frame, width=34, state="readonly")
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
        ok, msg = play_any_voice_sample(chosen, target_lang=lang_combo.get().strip(), log_cb=log)
        if not ok:
            messagebox.showwarning("Notice", msg)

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

    ttk.Button(tbl_btn_frame, text="▶ Test", width=7, command=play_speaker_voice_preview).pack(side="left", padx=2)
    ttk.Button(tbl_btn_frame, text="✔ Assign", style="Accent.TButton", command=assign_selected_voice_to_speaker).pack(side="left", padx=2)
    ttk.Separator(tbl_btn_frame, orient="vertical").pack(side="left", fill="y", padx=8, pady=2)
    ttk.Button(tbl_btn_frame, text="▶ Play Original Clip (Video)", command=play_speaker_original_clip).pack(side="left", padx=3)
    ttk.Button(tbl_btn_frame, text="🔗 Merge Characters (Ctrl/Shift)", command=merge_selected_speakers).pack(side="left", padx=3)

    # Compact Known Voice Profiles bar (Auto-Detect across videos)
    prof_frame = ttk.LabelFrame(tab_dubbing, text=" Known Voice Profiles (Auto-Detect) ", padding=4)
    prof_frame.pack(fill="x", padx=10, pady=2)

    prof_left = ttk.Frame(prof_frame)
    prof_left.pack(side="left", fill="both", expand=True)

    prof_tree = ttk.Treeview(prof_left, columns=("active", "name", "voice"), show="headings", height=2, selectmode="browse")
    prof_tree.heading("active", text="On")
    prof_tree.heading("name", text="Profile Name")
    prof_tree.heading("voice", text="Assigned Voice")
    prof_tree.column("active", width=40, anchor="center", stretch=False)
    prof_tree.column("name", width=220, anchor="w")
    prof_tree.column("voice", width=260, anchor="w")
    prof_tree.pack(side="left", fill="both", expand=True)

    prof_scroll = ttk.Scrollbar(prof_left, orient="vertical", command=prof_tree.yview)
    prof_tree.configure(yscrollcommand=prof_scroll.set)
    prof_scroll.pack(side="right", fill="y")

    def refresh_profiles_table():
        for r in prof_tree.get_children():
            prof_tree.delete(r)
        meta = load_speaker_profiles_meta()
        for pname, info in sorted(meta.items()):
            mark = "✓" if info.get("enabled", True) else "☐"
            prof_tree.insert("", tk.END, iid=pname, values=(mark, pname, info.get("voice", "⚡ Supertonic [M1]")))

    def toggle_selected_profile(event=None):
        if event is not None:
            item = prof_tree.identify_row(event.y)
            col = prof_tree.identify_column(event.x)
            if not item:
                return
            if event.type == tk.EventType.ButtonPress and col != "#1":
                return
        else:
            sel = prof_tree.selection()
            if not sel:
                messagebox.showinfo("Profiles", "Select a profile to toggle On/Off.")
                return
            item = sel[0]
        meta = load_speaker_profiles_meta()
        if item in meta:
            meta[item]["enabled"] = not meta[item].get("enabled", True)
            save_speaker_profiles_meta(meta)
            refresh_profiles_table()

    prof_tree.bind("<Button-1>", toggle_selected_profile)
    prof_tree.bind("<Double-1>", lambda e: toggle_selected_profile())

    def delete_selected_profile():
        sel = prof_tree.selection()
        if not sel:
            messagebox.showinfo("Profiles", "Select a profile to delete.")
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

    def reapply_profiles_to_current_project():
        segments = dub_state["data"].get("subtitles", [])
        if not segments:
            messagebox.showinfo("Profiles", "Load or analyze a video/subtitle project first.")
            return
        speech_audio = (
            dub_state["data"].get("diarization_audio")
            or dub_state["data"].get("vocals_audio")
            or dub_state["data"].get("extracted_audio")
        )
        if not speech_audio or not os.path.exists(speech_audio):
            messagebox.showwarning("Profiles", "Audio track not found yet. Please run 'Analyze & Detect Characters' first.")
            return

        thresh = get_selected_profile_threshold()
        max_spks = int(max_spk_spin.get())
        cur_prof = pitch_profile_var.get()
        use_df = bool(deepfilter_var.get())
        enhanced_wav = os.path.join(dub_state["folders"]["audio"], "diarization_enhanced.wav")

        def worker():
            try:
                diar_audio = speech_audio
                if use_df:
                    diar_audio = enhance_speech_deepfilternet(diar_audio, enhanced_wav, log_cb=log)
                log(f"[Profiles] Re-applying active voice profiles (threshold={thresh:.2f})...")
                segs_copy = [dict(s) for s in segments]
                new_segs, new_spks = diarize_segments_direct(
                    diar_audio, segs_copy, max_speakers=max_spks,
                    log_cb=log, profile=cur_prof, similarity_threshold=thresh
                )
                generate_speaker_previews(diar_audio, new_spks, dub_state["folders"]["speakers"])
                for seg in new_segs:
                    spk = seg.get("speaker", "Speaker_01")
                    spk_data = new_spks.get(spk, {})
                    if spk_data.get("is_profile") and spk_data.get("assigned_voice"):
                        seg["assigned_voice"] = spk_data["assigned_voice"]
                    else:
                        st_v = spk_data.get("supertonic_voice", "M1")
                        seg["assigned_voice"] = f"⚡ Supertonic [{st_v}]"

                dub_state["data"]["subtitles"] = new_segs
                dub_state["data"]["speakers"] = new_spks
                dub_state["data"]["steps_completed"]["diarization"] = True
                save_project(dub_state["data"], dub_state["proj_file"])
                root.after(0, refresh_speaker_table)
                root.after(0, refresh_subtitle_table)
                log("[Profiles] Voice profiles applied to current project.")
            except Exception as exc:
                log(f"[Profiles Error] {exc}")
                root.after(0, lambda: messagebox.showerror("Profile Error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    prof_ctrl = ttk.Frame(prof_frame)
    prof_ctrl.pack(side="right", fill="y", padx=(6, 2))

    prof_r1 = ttk.Frame(prof_ctrl)
    prof_r1.pack(fill="x", pady=1)
    ttk.Label(prof_r1, text="Match:").pack(side="left", padx=(0, 3))
    prof_sens_var = tk.StringVar(value="Balanced (0.50)")
    prof_sens_combo = ttk.Combobox(prof_r1, textvariable=prof_sens_var, values=["Strict (0.58)", "Balanced (0.50)", "Loose (0.42)"], width=15, state="readonly")
    prof_sens_combo.pack(side="left", padx=2)
    ttk.Button(prof_r1, text="🔄 Apply Profiles Now", style="Accent.TButton", command=reapply_profiles_to_current_project).pack(side="left", padx=3)

    prof_r2 = ttk.Frame(prof_ctrl)
    prof_r2.pack(fill="x", pady=1)
    ttk.Button(prof_r2, text="Toggle On/Off", command=lambda: toggle_selected_profile(None)).pack(side="left", padx=2)
    ttk.Button(prof_r2, text="🗑 Delete", command=delete_selected_profile).pack(side="left", padx=2)
    ttk.Button(prof_r2, text="📁 Folder", command=lambda: os.startfile(SPEAKER_PROFILES_DIR) if os.name == 'nt' else subprocess.run(['xdg-open', SPEAKER_PROFILES_DIR])).pack(side="left", padx=2)

    refresh_profiles_table()

    # 3. Nový rámec: Zoznam replík / titulkov a priradenie hlasov (Tab 1)
    sub_frame = ttk.LabelFrame(tab_dubbing, text=" 3. Subtitles & Voice Assignment (Ctrl/Shift selection, sortable columns) ", padding=6)
    sub_frame.pack(fill="both", expand=True, padx=10, pady=3)

    sub_toolbar = ttk.Frame(sub_frame)
    sub_toolbar.pack(fill="x", pady=(0, 4))

    ttk.Label(sub_toolbar, text="Line Voice:").pack(side="left", padx=(2, 2))
    sub_voice_combo = ttk.Combobox(sub_toolbar, width=34, state="readonly")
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
                pname, dur_sec = create_speaker_profile_from_segments(
                    v_path, selected_segs, chosen_voice,
                    speech_audio_path=speech_audio, use_separation=use_sep, log_cb=log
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
        ok, msg = play_any_voice_sample(chosen, target_lang=lang_combo.get().strip(), log_cb=log)
        if not ok:
            messagebox.showwarning("Warning", msg)

    ttk.Button(sub_toolbar, text="▶ Test", width=7, command=play_sub_voice_preview).pack(side="left", padx=2)
    ttk.Button(sub_toolbar, text="✓ Apply to Selected", style="Accent.TButton", command=assign_voice_to_selected_subtitles).pack(side="left", padx=3)
    ttk.Button(sub_toolbar, text="🎭 Create Profile from Selected", command=create_profile_from_selected_subtitles).pack(side="left", padx=3)
    ttk.Button(sub_toolbar, text="↺ Reset to Character", command=reset_selected_subtitles_voice).pack(side="left", padx=3)
    ttk.Button(sub_toolbar, text="Select All", command=lambda: sub_tree.selection_set(sub_tree.get_children())).pack(side="left", padx=3)

    sub_columns = ("id", "time", "speaker", "voice", "text")
    sub_tree = ttk.Treeview(sub_frame, columns=sub_columns, show="headings", height=5, selectmode="extended")

    sub_tree.heading("id", text="#", command=lambda: sort_treeview(sub_tree, "id", sub_tree_sort_state))
    sub_tree.heading("time", text="Timing", command=lambda: sort_treeview(sub_tree, "time", sub_tree_sort_state))
    sub_tree.heading("speaker", text="Character", command=lambda: sort_treeview(sub_tree, "speaker", sub_tree_sort_state))
    sub_tree.heading("voice", text="Assigned Voice", command=lambda: sort_treeview(sub_tree, "voice", sub_tree_sort_state))
    sub_tree.heading("text", text="Subtitle Text", command=lambda: sort_treeview(sub_tree, "text", sub_tree_sort_state))

    sub_tree.column("id", width=45, anchor="center")
    sub_tree.column("time", width=180, anchor="center")
    sub_tree.column("speaker", width=95, anchor="center")
    sub_tree.column("voice", width=220, anchor="w")
    sub_tree.column("text", width=480, anchor="w")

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
            if default_engine != "supertonic" and not s.get("voice_override"):
                st_voice = speakers.get(spk, {}).get("supertonic_voice") or "M1"
                if assigned_v == f"⚡ Supertonic [{st_voice}]":
                    assigned_v = engine_var.get()

            time_str = f"{format_timestamp_srt(s['start'])} --> {format_timestamp_srt(s['end'])}"
            sub_tree.insert("", tk.END, iid=str(sid), values=(sid, time_str, spk, assigned_v, s.get("text", "")))

    def on_default_engine_change(event=None):
        if engine_var.get() in CLONE_ENGINES:
            clone_var.set(engine_var.get())
        refresh_speaker_table()
        refresh_subtitle_table()

    engine_combo.bind("<<ComboboxSelected>>", on_default_engine_change)
    clone_combo.bind("<<ComboboxSelected>>", lambda e: [refresh_speaker_table(), refresh_subtitle_table()])
    lang_combo.bind("<<ComboboxSelected>>", lambda e: [update_engine_options(), update_tab1_voices_dropdown(), update_spk_voices_dropdown(), refresh_speaker_table(), refresh_subtitle_table()])

    # 4. Rámec ovládania spustenia dabingu
    dub_ctrl_frame = ttk.LabelFrame(tab_dubbing, text=" 4. Dubbing Execution ", padding=5)
    dub_ctrl_frame.pack(fill="x", padx=10, pady=3)

    btn_row = ttk.Frame(dub_ctrl_frame)
    btn_row.pack(fill="x", pady=2)

    analyze_btn = ttk.Button(btn_row, text="▶ 1. Analyze & Diarize", style="Accent.TButton")
    analyze_btn.pack(side="left", padx=5)

    export_work_btn = ttk.Button(btn_row, text="Export Translation (Mode B)")
    export_work_btn.pack(side="left", padx=5)

    import_work_btn = ttk.Button(btn_row, text="Import Translation (Mode B)")
    import_work_btn.pack(side="left", padx=5)

    dub_btn = ttk.Button(btn_row, text="🚀 2. Generate Dub & Export Video", style="Accent.TButton")
    dub_btn.pack(side="left", padx=5)

    batch_dub_btn = ttk.Button(btn_row, text="🚀 Batch Dubbing (Folder)", style="Accent.TButton")
    batch_dub_btn.pack(side="left", padx=5)

    reset_proj_btn = ttk.Button(btn_row, text="🗑️ Clear Project Cache")
    reset_proj_btn.pack(side="left", padx=5)

    cancel_btn = ttk.Button(btn_row, text="⏹ Cancel", state="disabled")
    cancel_btn.pack(side="right", padx=5)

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

    def process_analyze(v_path, srt_p=None, is_batch=False):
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

            use_sep = sep_var.get()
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

            center_wav = os.path.join(dub_state["folders"]["audio"], "diarization_center.wav")
            if not os.path.exists(center_wav):
                extracted_center = extract_center_channel_for_diarization(
                    v_path, center_wav, audio_stream_index=src_audio_idx, log_cb=log
                )
            else:
                extracted_center = center_wav

            diarization_audio = extracted_center if extracted_center and os.path.exists(extracted_center) else speech_audio
            if deepfilter_var.get():
                enhanced_wav = os.path.join(dub_state["folders"]["audio"], "diarization_enhanced.wav")
                diarization_audio = enhance_speech_deepfilternet(diarization_audio, enhanced_wav, log_cb=log)
            dub_state["data"]["diarization_audio"] = diarization_audio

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
                            from faster_whisper import WhisperModel
                            whisper = WhisperModel("medium", device=DEVICE, compute_type="float16" if "cuda" in DEVICE else "int8")
                            segments_raw, _ = whisper.transcribe(speech_audio, vad_filter=True)
                            segments = []
                            srt_lines = []
                            for idx_s, s in enumerate(segments_raw, 1):
                                if s.text.strip():
                                    s_start = round(s.start, 3)
                                    s_end = round(s.end, 3)
                                    srt_lines.append(f"{idx_s}\n{format_timestamp_srt(s_start)} --> {format_timestamp_srt(s_end)}\n{s.text.strip()}\n")
                                    segments.append({
                                        "id": idx_s,
                                        "start": s_start,
                                        "end": s_end,
                                        "text": s.text.strip(),
                                        "speaker": "Speaker_01",
                                        "assigned_voice": ""
                                    })
                            del whisper
                            clear_vram()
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
                from faster_whisper import WhisperModel
                whisper = WhisperModel("medium", device=DEVICE, compute_type="float16" if "cuda" in DEVICE else "int8")
                segments_raw, _ = whisper.transcribe(speech_audio, vad_filter=True)
                segments = []
                for s in segments_raw:
                    if s.text.strip():
                        segments.append({
                            "id": len(segments) + 1,
                            "start": round(s.start, 3),
                            "end": round(s.end, 3),
                            "text": s.text.strip(),
                            "speaker": "Speaker_01",
                            "assigned_voice": ""
                        })
                del whisper
                clear_vram()

            if dub_state["cancel_requested"]:
                return False

            has_diarization = dub_state["data"].get("steps_completed", {}).get("diarization", False)
            existing_speakers = dub_state["data"].get("speakers", {})
            force_re = force_reanalyze_var.get()

            if has_diarization and existing_speakers and not force_re:
                log(f"[Analysis] Using existing character analysis and voice assignments from project ({len(existing_speakers)} characters). Diarization skipped.")
                speakers = existing_speakers
                segments = sync_subtitles_with_disk(dub_state["data"].get("subtitles", []), segments, speakers)
                prog_var.config(value=80)
            else:
                max_spks = int(max_spk_spin.get())
                cur_prof = pitch_profile_var.get()
                prof_thresh = get_selected_profile_threshold()
                segments, speakers = diarize_segments_direct(
                    diarization_audio, segments, max_speakers=max_spks,
                    log_cb=log, profile=cur_prof, similarity_threshold=prof_thresh
                )
                prog_var.config(value=80)

                if dub_state["cancel_requested"]:
                    return False

                log("[Preview] Preparing clean voice samples...")
                generate_speaker_previews(diarization_audio, speakers, dub_state["folders"]["speakers"])

                # Assign each subtitle line its character's default voice (Supertonic or Voice Profile)
                for seg in segments:
                    spk = seg.get("speaker", "Speaker_01")
                    spk_data = speakers.get(spk, {})
                    if spk_data.get("is_profile") and spk_data.get("assigned_voice"):
                        seg["assigned_voice"] = spk_data["assigned_voice"]
                    else:
                        st_v = spk_data.get("supertonic_voice", "M1")
                        seg["assigned_voice"] = f"⚡ Supertonic [{st_v}]"

                dub_state["data"]["steps_completed"]["diarization"] = True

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

    def process_dub(is_batch=False, engine_selection=None):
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

            tgt_lang, dub_engine, clone_engine = engine_selection or (lang_combo.get().strip(), *selected_engines())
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
                resolved_subtitles.append({**item, "synthesis_voice": (active, voice, ref)})
            subtitles = merge_continuous_subtitles(resolved_subtitles, max_gap=0.40, speakers=spks_map)

            # Clean legacy index-based audio chunks (hash-based chunks are preserved)
            gen_dir = dub_state["folders"]["generated"]
            if os.path.exists(gen_dir):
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

            tts_engine = DynamicDubbingEngine(target_lang=tgt_lang, engine_type=dub_engine, state=dub_state)

            total_subs = len(subtitles)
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
                    cache_sig = f"[{act_engine}:{tgt_lang}:{_voice_key}:{allocated_time:.6f}]\n{text}".strip()
                else:
                    cache_sig = f"[{act_engine}:{_voice_key}]\n{text}".strip()
                _chunk_hash = _hashlib.md5(cache_sig.encode("utf-8")).hexdigest()[:12]
                # Backward compatibility: reuse legacy sub_{sub_id} audio chunk if identical
                _old_key = item.get("audio_chunk_key", f"sub_{sub_id:05d}")
                raw_wav = os.path.join(dub_state["folders"]["generated"], f"raw_{_chunk_hash}.wav")
                final_gen_wav = os.path.join(dub_state["folders"]["generated"], f"sub_{_chunk_hash}.wav")
                sub_txt = os.path.join(dub_state["folders"]["generated"], f"sub_{_chunk_hash}.txt")
                # Backward compatibility: check legacy sub_{sub_id} files
                _old_wav = os.path.join(dub_state["folders"]["generated"], f"{_old_key}.wav")
                _old_txt = os.path.join(dub_state["folders"]["generated"], f"{_old_key}.txt")
                if not os.path.exists(final_gen_wav) and os.path.exists(_old_wav):
                    try:
                        import shutil as _shutil
                        _shutil.copy2(_old_wav, final_gen_wav)
                        if os.path.exists(_old_txt):
                            _shutil.copy2(_old_txt, sub_txt)
                    except Exception:
                        pass
                cache_valid = False

                if os.path.exists(final_gen_wav) and os.path.getsize(final_gen_wav) > 100 and os.path.exists(sub_txt):
                    try:
                        with open(sub_txt, "r", encoding="utf-8-sig") as f:
                            if f.read().strip() == cache_sig:
                                cache_valid = True
                    except Exception:
                        cache_valid = False

                if cache_valid:
                    cached_lines_count += 1
                else:
                    new_lines_count += 1
                    log(f"[Synthesis ({act_engine})] ({idx+1}/{total_subs}) [{spk} | {act_voice or os.path.basename(act_ref_wav or '')}] '{text[:35]}...'")
                    
                    _, persona_eq = tts_engine.generate_speech(
                        text=text,
                        spk_id=spk,
                        ref_voice_wav=act_ref_wav,
                        output_wav_path=raw_wav,
                        target_duration=allocated_time,
                        log_cb=log,
                        explicit_voice=act_voice,
                        explicit_engine=act_engine
                    )
                    fit_audio_strictly_to_slot(raw_wav, final_gen_wav, allocated_time, eq_persona=persona_eq)

                    with open(sub_txt, "w", encoding="utf-8") as f:
                        f.write(cache_sig + "\n")

                item["final_audio"] = final_gen_wav
                item["audio_chunk_key"] = f"sub_{_chunk_hash}"
                item["actual_start"] = item["start"]
                generated_items.append(item)
                prog_var.config(value=int((idx + 1) / max(1, total_subs) * 75))

            log(f"[Synthesis] Done: {cached_lines_count} lines loaded from cache, {new_lines_count} newly synthesized.")
            tts_engine.unload_model()
            tts_engine = None

            if dub_state["cancel_requested"]:
                log("[Dubbing] Dubbing was cancelled by user.")
                return False

            v_path = dub_state["video_path"]
            src_audio_idx = get_selected_audio_track_index(v_path, is_batch=is_batch)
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
            
            v_rms = 0.075
            vocals_file = dub_state["data"].get("vocals_audio")
            if vocals_file and os.path.exists(vocals_file):
                v_data, _ = sf.read(vocals_file)
                if len(v_data.shape) > 1:
                    v_data = np.mean(v_data, axis=1)
                active_v = v_data[np.abs(v_data) > 0.015]
                if len(active_v) > 0:
                    v_rms = float(np.clip(np.sqrt(np.mean(active_v**2)), 0.050, 0.085))

            log(f"[Mixer] Running Anti-Collision Manager (Matched RMS: {v_rms:.3f})...")
            dialogue_track = assemble_dialogue_track_anticollision(generated_items, total_video_dur, target_rms=v_rms)

            mixed_master_wav = os.path.join(dub_state["folders"]["output"], "final_master_audio.wav")
            orig_audio = dub_state["data"]["extracted_audio"]
            bgm_audio = dub_state["data"].get("bgm_audio", orig_audio)

            d_vol = float(dlg_vol_var.get())
            b_vol = float(bg_vol_var.get())
            duck_val = float(duck_var.get())

            log(f"[Mixer] Applying Master Pass-through (Dubbing: {int(d_vol*100)}%, Background: {int(b_vol*100)}%, Ducking: {int(duck_val*100)}%)...")
            create_adaptive_master_mix(orig_audio, bgm_audio, dialogue_track, generated_items, mixed_master_wav, dlg_vol=d_vol, bg_vol=b_vol, ducking=duck_val)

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

            from faster_whisper import WhisperModel
            whisper = WhisperModel("medium", device=DEVICE, compute_type="float16" if "cuda" in DEVICE else "int8")
            segments_raw, info = whisper.transcribe(speech_audio, vad_filter=True)

            srt_lines = []
            parsed_segments = []
            idx = 1
            for s in segments_raw:
                if dub_state["cancel_requested"]:
                    break
                txt = s.text.strip()
                if txt:
                    s_start = round(s.start, 3)
                    s_end = round(s.end, 3)
                    srt_lines.append(f"{idx}\n{format_timestamp_srt(s_start)} --> {format_timestamp_srt(s_end)}\n{txt}\n")
                    parsed_segments.append({
                        "id": idx,
                        "start": s_start,
                        "end": s_end,
                        "text": txt,
                        "speaker": "Speaker_01",
                        "assigned_voice": ""
                    })
                    idx += 1

            del whisper
            clear_vram()

            if dub_state["cancel_requested"]:
                log("[Whisper] Cancelled by user.")
                return

            if not parsed_segments:
                log("[Whisper] No speech detected in the audio track.")
                messagebox.showinfo("Whisper", "No speech detected in the audio track.")
                return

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

    def task_analyze():
        v = video_entry.get().strip()
        s = sub_entry.get().strip()
        process_analyze(v, srt_p=s, is_batch=False)

    def task_dub():
        process_dub(is_batch=False)

    def task_batch_dub():
        try:
            v_entry_val = video_entry.get().strip()
            if v_entry_val and os.path.exists(v_entry_val):
                folder_to_scan = os.path.dirname(os.path.abspath(v_entry_val))
            else:
                folder_to_scan = SCRIPT_DIR

            log(f"[Batch] Scanning folder: {folder_to_scan}")
            tgt_lang = lang_combo.get().strip()
            default_engine, clone_engine = selected_engines()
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
                if not force_reanalyze_var.get() and is_batch_video_up_to_date(vid_file, sub_file, tgt_lang, default_engine, clone_engine):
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

                # Step 1: Character Analysis & Audio Separation
                ok_analyze = process_analyze(vid_file, srt_p=sub_file, is_batch=True)
                if dub_state["cancel_requested"]:
                    break
                if not ok_analyze:
                    raise RuntimeError(f"Analysis failed for {os.path.basename(vid_file)}. See the log for details.")

                # Step 2: Speech Synthesis & Video Export
                ok_dub = process_dub(is_batch=True, engine_selection=(tgt_lang, default_engine, clone_engine))
                if dub_state["cancel_requested"]:
                    break
                if not ok_dub:
                    raise RuntimeError(f"Dubbing failed for {os.path.basename(vid_file)}. See the log for details.")

                completed_count += 1
                log(f"[Batch] ({b_idx + 1}/{total_videos}) COMPLETED: {os.path.basename(vid_file)}")

            if dub_state["cancel_requested"]:
                log(f"[Batch] Interrupted on user request. Completed: {completed_count} of {total_videos} videos.")
                messagebox.showinfo("Cancelled", f"Batch processing was cancelled by user.\nCompleted {completed_count} of {total_videos} videos.")
            else:
                log(f"[Batch] Done! All {completed_count} videos successfully dubbed and exported.")
                messagebox.showinfo("Batch Dubbing Done", f"Successfully completed batch dubbing for all {completed_count} videos!")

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

    reset_proj_btn.config(command=reset_project_memory)
    analyze_btn.config(command=lambda: threading.Thread(target=task_analyze, daemon=True).start())
    dub_btn.config(command=lambda: threading.Thread(target=task_dub, daemon=True).start())
    batch_dub_btn.config(command=lambda: threading.Thread(target=task_batch_dub, daemon=True).start())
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
