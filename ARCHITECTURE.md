# Codebase Architecture & File Map

Quick navigation map for codebase structure and module responsibilities.

---

## 1. Directory Tree

```text
py_AI_voice_dubbing/
├── py_ai_voice_dubbing.py          # App entry point (launches modules.gui.create_app())
├── cli_text_tts.py                 # Standalone CLI for Tab 2 text/.txt/.srt/.vtt -> MP3 only
├── AGENTS.md                       # Core system directives and developer rules
├── ARCHITECTURE.md                 # This navigation map
│
└── modules/
    ├── bootstrap.py                # Auto-dependency check & installer for TTS engines
    ├── ai_worker.py                # JSON subprocess jobs for analysis, profiles, previews and synthesis
    ├── ai_runtime.py               # On-demand PyTorch setup and device selection inside AI jobs
    ├── config.py                   # Hardware/thread limits, device setup, paths, voice rankings
    ├── audio_utils.py              # FFmpeg processing, silence trim, resampling, VRAM, voice catalog
    ├── subtitles.py                # SRT/VTT/ASS parsing, dialogue text extraction, sentence tokenizer
    ├── diarization.py              # Speaker segmentation, F0 pitch/gender analysis, voice matching
    ├── dialogue_detection.py       # Subtitle windows, offline word/overlap filters, speaker references
    ├── speaker_identification.py   # Shared voice identification for fixed and dynamic character counts
    ├── mixer.py                    # Audio mixer, Foley/SFX passthrough, ducking, video muxing
    ├── narration_core.py           # Shared Tab 2 text/subtitle-to-MP3 synthesis core (GUI + CLI)
    ├── multi_file_narration.py     # Backward-compatible re-exporter for tab2_multi_file
    │
    ├── tts/                        # TTS ENGINES
    │   ├── __init__.py             # DynamicDubbingEngine + sample preview player
    │   ├── supertonic_engine.py    # Local ONNX Supertonic TTS (voices M1-M5, F1-F5)
    │   ├── edge_engine.py          # Microsoft Edge TTS online neural voices
    │   ├── xtts_engine.py          # Local Coqui XTTS v2 voice cloning
    │   ├── higgs_engine.py         # Local Higgs TTS 3 through Transformers
    │   └── chatterbox_engine.py    # Local Chatterbox V3 Japanese and Czech fine-tune
    │
    └── gui/                        # PROCEDURAL TKINTER GUI
        ├── __init__.py             # create_app() - root window, theme, tabs & status bar assembly
        ├── status_log_panel.py     # Bottom shared panel (progress bar, status, VRAM, log box)
        ├── tab1_video_dubbing.py   # Tab 1: Video dubbing studio, diarization & dialogue tables, batch dub
        ├── tab2_narration_host.py  # Tab 2 Host: Radio switcher (Single Text vs Multi-File)
        ├── tab2_single_text.py     # Tab 2A: Single text/SRT narration & multi-voice sentence synthesis
        └── tab2_multi_file.py      # Tab 2B: Multi-file dubbing (.txt/.srt) with row override priority
```

---

## 2. Module Responsibilities Quick Lookup

| Task / Feature | File Location | Responsibility |
| :--- | :--- | :--- |
| **App Launch** | `py_ai_voice_dubbing.py` | Bootstraps GUI via `create_app().mainloop()`. |
| **CLI Text TTS** | `cli_text_tts.py` | Procedural CLI for Tab 2 text/subtitle-to-MP3 synthesis only (no video dubbing). |
| **Narration Core** | `modules/narration_core.py` | Shared Tab 2 synthesis, chunk-disable/cache, and MP3 export logic for GUI & CLI. |
| **Bootstrap** | `modules/bootstrap.py` | Startup dependency check and pip installer for optional TTS engines. |
| **Config & Voices** | `modules/config.py` | `SUPERTONIC_MALE_RANKED`, catalogs, thread-spin fixes, paths. |
| **Audio Operations** | `modules/audio_utils.py` | `convert_to_mp3_160k`, `trim_audio_silence`, voice list scanner. |
| **Subtitles & Text** | `modules/subtitles.py` | Clean dialogue extractor (`extract_clean_text_from_srt`), sentence tokenizer. |
| **Diarization** | `modules/diarization.py` | Speaker clustering, F0 pitch profiling, character assignments. |
| **Audio Mixing** | `modules/mixer.py` | BGM/Foley passthrough, anti-collision timeline alignment, video muxing. |
| **TTS Models** | `modules/tts/` | Supertonic, Edge, XTTS, Higgs TTS 3, and Chatterbox synthesis. |
| **Main Window** | `modules/gui/__init__.py` | Creates root, registers cross-tab voice listeners, starts log queue. |
| **Status & Logs** | `modules/gui/status_log_panel.py` | Shared progress bar, VRAM indicator, scrolling log console. |
| **Tab 1: Video Dubbing** | `modules/gui/tab1_video_dubbing.py` | Full video dubbing UI and background processing tasks. |
| **Tab 2: Mode Switcher** | `modules/gui/tab2_narration_host.py`| Radiobox toggle between Single and Multi modes without state loss. |
| **Tab 2A: Single Text** | `modules/gui/tab2_single_text.py` | Single text/SRT input, phrase assignment table, MP3 generation. |
| **Tab 2B: Multi-File Dub** | `modules/gui/tab2_multi_file.py` | Folder file scanner (.txt/.srt), checkboxes, row overrides, auto-save. |
