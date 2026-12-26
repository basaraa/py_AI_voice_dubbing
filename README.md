# Local AI Video Dubbing & Localization Studio 🎬🎙️

An advanced, offline-first local AI dubbing and multi-voice narration studio built with Python and Tkinter. It automates speech separation, character diarization, pitch-aware voice assignment, neural speech synthesis (Supertonic, Edge-TTS, Coqui XTTS-v2), and adaptive audio mastering with full sound effect (SFX) preservation.

> [!NOTE]
> **Research & Educational Exploration**: This project was developed as an experimental exploration to test the boundaries of artificial intelligence in audio-to-audio dubbing and text-to-audio speech synthesis. Please see the [Disclaimer & Ethical Use](#-disclaimer--educational--research-purpose) section before using this tool.

---

## 🌟 Key Features

### 🎬 Tab 1: Video Dubbing Studio
* **Automated Audio Extraction & Separation**:
  * Extracts audio from any container (`.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`, etc.).
  * **Smart Audio Track Selection**: Automatically probes streams via `ffprobe`, skips existing `AI Dubbing` tracks when re-dubbing MKVs, and preserves the original audio track; includes a compact **Track:** selector for multi-audio videos.
  * Uses **HTDemucs** (`--two-stems vocals`) to isolate clean dialogue while isolating the background music and sound effects (BGM & SFX).
* **AI Character Diarization & F0 Pitch Profiling**:
  * Offline speaker clustering via **WeSpeaker**, **SpeechBrain ECAPA-TDNN** or **Resemblyzer**.
  * **Dual Pitch Profiles**:
    * **Asia (China, Japan, Korea)** *(Default)*: Tailored for tonal and pitch-accent languages with higher fundamental frequencies (Male: < 160 Hz, Female: > 185 Hz, Dead-zone: 160–185 Hz).
    * **Western / Europe (US, EU)**: Tailored for lower European male pitches (Male: < 142 Hz, Female: > 168 Hz, Dead-zone: 142–168 Hz).
  * Automatically tags gender (`Male 👨`, `Female 👩`, `? Uncertain`) and assigns suitable voices.
  * In dynamic mode, lines without usable speech go to `Review`. They never train a character or a saved profile.
* **Character Voice Audition & Customization**:
  * **▶ Play Original Clip (Video)**: Instant playback of the character's real original dialogue slice cut directly from the video vocals, making it effortless to identify the character and verify their real voice/gender.
  * **▶ Test**: Instant compact playback (25 ms cached) of whichever voice is currently chosen in the dropdown.
  * **🔗 Merge Characters (Ctrl/Shift)**: Select multiple characters in the table to instantly merge them into a single character (reassigning all dialogue lines, merging speech durations, and updating project data).
  * Interactive dropdown for detected characters to choose any voice:
    * ⚡ **Supertonic**: Local ONNX neural voices (`M1`..`M5`, `F1`..`F5`).
    * 🎙️ **Edge-TTS**: High-fidelity neural voices.
    * 🧬 **Voice Cloning**: Any custom `.wav` / `.mp3` reference voice from `./voices/`.
  * **Preview Button**: Instantly sample any voice before rendering.
* **Full-Featured Subtitle & Voice Table**:
  * Displays timecodes, assigned character, assigned voice, and subtitle text.
  * Extended selection (hold `Ctrl` or `Shift` to multi-select lines) with sortable columns (by ID, timing, character, voice, or text).
  * Override individual lines with custom voices or reset back to character defaults.
* **Smart Incremental Caching & 3-Phase Subtitle Sync**:
  * Content-hash caching (`sub_{hash12}.wav`): editing or deleting lines in your `.srt` file does **not** cause cascading re-generation.
  * Only modified lines are synthesized; unchanged lines load instantly from disk cache.
* **Studio Master Mixer with SFX & Background Preservation**:
  * Dubbing attenuation mask only applies while speech is actively playing (using synthesized audio duration, not wide `.srt` intervals).
  * **100% Bit-Perfect Passthrough**: Background music, room ambiance, whispers, screams, spell sounds, and foley before and after each sentence are fully preserved without dead silence.
  * **Dynamic Transient Detection**: High-energy spikes (screams, crashes, glass breaking, sword clashes, magic whooshes) pass through at up to 65% volume even during speech.
  * Ducking slider (default `0%` disabled) allows fine-tuning background attenuation.
* **🚀 Batch Dubbing Mode**:
  * Dub entire directories of videos with a single click.
  * Automatically pairs video files with matching subtitles (e.g., `movie.mp4` with `movie.srt`, `movie.en.srt`, `movie.ja.srt`, or `movie.cs.srt`).
  * Automatically detects already dubbed files and skips processing if the `.srt` has not been modified.

---

### 🎙️ Tab 2: Text Narration & Multi-Voice Speech
* **Mode Switcher (Single Text vs. Multi-File Dubbing)**:
  * Switch seamlessly between **Single Text Narration** and **Multi-File Dubbing** via radio buttons with full in-memory state preservation.
* **Single Text — Sentence-Level Multi-Voice Synthesis**:
  * Paste text or import `.txt` / `.srt` files; sentences are automatically parsed (supporting English, European punctuation `.!?`, and Japanese/CJK punctuation `。！？「」`).
  * Assign different voices to different sentences or characters in a sortable, multi-select table.
* **Multi-File Dubbing (`.txt` / `.srt` Batch Mode)**:
  * Auto-scans `.txt` and `.srt` files in the root folder (with an optional **Recursive Scan** checkbox, unchecked by default) and automatically strips SRT timestamps/tags.
  * Per-file checkboxes (`☑ Yes` / `☐ No`) and per-file voice assignment (defaulting to `SUPERTONIC_MALE_RANKED[0]`, i.e. `M5`).
  * Click any file to inspect its sentences; assign row-level voice overrides using `Ctrl`/`Shift` multi-selection (row overrides take priority and are preserved even when changing the file-level voice), with **Reset** buttons to revert to file defaults.
  * **Zero-Click Auto-Save**: Exports each dubbed file directly to the root directory with timestamped naming (`<filename>_%Y%m%d_%H%M%S.mp3`).
* **Companion Cache Verification**:
  * Every generated sentence chunk generates a companion `.txt` signature (`[engine:voice:speed]\ntext`).
  * If text or voice changes, only that specific chunk is regenerated; existing chunks are reused seamlessly.
* **Instant Export**:
  * Concatenates all sentence chunks with natural pauses, normalizes peak levels, and exports to 160 kbps MP3 or uncompressed WAV.

---

### 🌐 Supported Languages & TTS Engines
| Language | Code | Supertonic (Local ONNX) | Edge-TTS (Online) | XTTS-v2 (Cloning) |
|---|:---:|:---:|:---:|:---:|
| **Czech** | `cs` | ✅ (M1-M5, F1-F5) | ✅ Antonín, Vlasta | ✅ Native |
| **Slovak** | `sk` | ✅ (M1-M5, F1-F5) | ✅ Lukáš, Viktória | ✅ Native (CS/SK) |
| **Japanese** | `ja` | ✅ (M1-M5, F1-F5) | ✅ Nanami, Keita, Aoi, Naoki | ✅ Native |
| **English** | `en` | ✅ (M1-M5, F1-F5) | ✅ Guy, Jenny, Christopher | ✅ Native |
| **German** | `de` | ✅ (M1-M5, F1-F5) | ✅ Conrad, Katja | ✅ Native |
| **Polish** | `pl` | ✅ (M1-M5, F1-F5) | ✅ Marek, Zofia | ✅ Native |

---

## 📁 Project Structure

```text
py_AI_voice_dubbing/
├── py_ai_voice_dubbing.py          # Application entry point (launches Tkinter GUI)
├── ARCHITECTURE.md                 # Codebase architecture & module lookup map
├── AGENTS.md                       # System directives & coding rules
├── requirements.txt                # Python dependencies
├── README.md
├── voices/                         # Custom reference audio samples (.wav/.mp3) for XTTS voice cloning
├── speaker_profiles/               # Known Voice Profiles (.wav, .npy embeddings, profiles.json) for auto-detection
└── modules/                        # Modular core package
    ├── __init__.py
    ├── config.py                   # Runtime patches, device/CUDA config, paths, and voice catalogs
    ├── audio_utils.py              # FFmpeg/ffprobe wrappers, track detection, F0 pitch, VRAM, Demucs separation
    ├── diarization.py              # ECAPA-TDNN/Resemblyzer speaker clustering & Known Voice Profile matching
    ├── speaker_identification.py   # Shared voice identification for fixed and dynamic character counts
    ├── subtitles.py                # SRT/ASS parsing, sentence splitting, and project.json state sync
    ├── mixer.py                    # Anti-collision dialogue assembly, adaptive SFX mixer & video export
    ├── gui/                        # Procedural Tkinter GUI package
    │   ├── __init__.py             # create_app() window & notebook assembly
    │   ├── status_log_panel.py     # Shared bottom progress bar, VRAM monitor & log console
    │   ├── tab1_video_dubbing.py   # Tab 1: Video Dubbing Studio & batch video processor
    │   ├── tab2_narration_host.py  # Tab 2 Host: Radio mode switcher (Single vs. Multi-File)
    │   ├── tab2_single_text.py     # Tab 2A: Single text/SRT narration & multi-voice speech
    │   └── tab2_multi_file.py      # Tab 2B: Multi-file .txt/.srt dubbing with row overrides
    └── tts/                        # Separated TTS engine backends
        ├── __init__.py             # DynamicDubbingEngine router & voice sample preview player
        ├── supertonic_engine.py    # Local ONNX Supertonic TTS backend
        ├── edge_engine.py          # Microsoft Edge-TTS async backend
        └── xtts_engine.py          # Coqui XTTS-v2 voice cloning backend
```

---

## 💻 System Requirements

* **Operating System**: Windows 10/11, Linux, or macOS.
* **Python**: `3.10`, `3.11`, or `3.12` (Python 3.12 recommended).
* **FFmpeg**: Must be installed and accessible in your system `PATH`.
* **Hardware**:
  * **GPU** (Recommended): NVIDIA GPU with 4GB+ VRAM (CUDA 12.x or 11.8).
  * **CPU**: Multicore CPU with 8GB+ RAM (Supertonic runs locally on CPU via ONNX Runtime with zero idle thread-spinning).

---

## 📦 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/voice_dub.git
cd voice_dub
```

### 2. Install FFmpeg
* **Windows**: Download from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) or install via winget / scoop:
  ```powershell
  winget install Gyan.FFmpeg
  ```
  Ensure `ffmpeg -version` works in your terminal.
* **Linux (Ubuntu/Debian)**:
  ```bash
  sudo apt update && sudo apt install -y ffmpeg
  ```
* **macOS**:
  ```bash
  brew install ffmpeg
  ```

### 3. Install PyTorch with CUDA
For optimal performance with an NVIDIA GPU, install PyTorch with CUDA support first:
```bash
# For CUDA 12.4 / 12.6
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Or for CPU-only:
pip install torch torchvision torchaudio
```

### 4. Install Dependencies
Install all required packages using the provided `requirements.txt`:
```bash
pip install -r requirements.txt
```

Or install packages individually:
```bash
pip install supertonic edge-tts soundfile sounddevice numpy scipy demucs TTS transformers onnxruntime speechbrain resemblyzer faster-whisper
```

---

## 🚀 Running the Application

Launch the studio by running:
```bash
python dubbing.py
```

---

## 📁 Directory Structure

```text
voice_dub/
├── dubbing.py                  # Main application script
├── requirements.txt            # Python dependencies
├── README.md                   # Documentation
│
├── voices/                     # Custom reference voice cloning library
│   ├── narrator.mp3            # Reference audio sample (3-15 seconds)
│   ├── narrator.txt            # (Optional) Companion text of what is said
│   └── hero_voice.wav
│
├── output_narration/           # Output directory for Tab 2 MP3 speech exports
│
└── <video_name>_ai_dub/        # Auto-generated project directory per video (Tab 1)
    ├── project.json            # Persistent project state, character & line voice mapping
    ├── audio/
    │   └── extracted_audio.wav # Full raw audio track extracted from the video
    ├── separation/
    │   ├── vocals.wav          # Isolated dialogue track (HTDemucs)
    │   └── bgm.wav             # Isolated background music & SFX track
    ├── speakers/
    │   └── Speaker_01_sample.wav # Clean preview sample for each character
    ├── generated/
    │   ├── sub_a1b2c3d4e5f6.wav # Incremental audio chunk for each subtitle line
    │   └── sub_a1b2c3d4e5f6.txt # Cache signature for instant change detection
    └── output/
        ├── final_master_audio.wav # Master mixed audio track
        └── <video>_dubbed_<lang>_<timestamp>.mkv # Final dubbed video output
```

---

## 📖 Usage Guide

### Higgs precision

Both tabs share the **Higgs Precision** selector next to **Clone Model**. Choose **NF4** (4-bit, default) for lower GPU memory use or **BF16** (16-bit) on a compatible NVIDIA GPU with enough free memory. CPU inference always uses BF16. The selection applies to the next preview or generation job and stays fixed throughout a batch. Higgs keeps separate cached recordings for each precision. Existing CUDA recordings remain available under NF4.

### Tab 1: Video Dubbing Workflow

1. **Select Video File**:
   * Click **Browse...** to pick your input video (`.mp4`, `.mkv`, etc.).
   * If the video contains multiple audio streams (or an existing `AI Dubbing` track), the **Track:** selector automatically picks the first non-AI original audio track (you can also switch it manually).
2. **Select Subtitles**:
   * **Mode A (Existing Subtitles)**: Pick your `.srt` / `.ass` subtitle file translated into the target language.
   * **Mode B (Auto-Transcribe)**: Auto-transcribes the original audio using Whisper if no subtitles are available.
3. **Configure Settings**:
   * **Default Engine**: Choose Supertonic (Local), Edge-TTS (Online), or Voice Cloning (XTTS-v2).
   * **Language**: Select target language (`cs`, `sk`, `ja`, `en`, `de`, `pl`).
   * **Gender / F0**: Choose `Asia (China, Japan, Korea)` for Asian films/anime, or `Western / Europe` for European/American content.
   * **Ducking**: Leave at `0%` to preserve all background music and sound effects at full volume.
   * Enable **Dynamic Characters** next to **Clean Speech** to disable the **Max Characters** limit. Each detected identity gets its own character. Supertonic has five voices per gender, so larger casts may reuse a synthesis voice.
   * In **Known Voice Profiles**, use Ctrl-click to select individual rows or Shift-click for a range. Only enabled profiles in the selection participate. **Clear Selection** restores all enabled profiles. Clicking the **On** column changes whether a profile is enabled.
4. **Step 1: Analyze & Diarize**:
   * Click **▶ 1. Analyze & Diarize**.
   * Both modes check the chosen profiles first and group the remaining speech by voice. A matched profile keeps its assigned voice. **Max Characters** limits automatic voice assignments only. Additional identities can share a voice without contributing to its reference samples. Use **Apply Profiles Now** to repeat recognition on an open project. Reanalysis replaces previous line assignments.
   * Check lines marked with `?` in the Character column before exporting. Weak, noisy or overlapping speech can lead to missed matches or extra characters. Each subtitle cue retains one character.
   * A short reply can match a saved profile even if it is that character's only line. The detector checks recurring voices across scenes and uses neighboring subtitles when the audio also supports a continuation. Dynamic mode sends unresolved short replies to `Review`. The log reports profile coverage and single-line identities. For older saved results, select **Force re-analyze characters** before analysis to run the updated detector.
   * The system separates audio with HTDemucs, detects distinct characters, and estimates pitch.
   * Preview characters in the table and customize their default voices using the **Voice for character** dropdown and **✔ Assign Voice to Character**.
5. **Customize Subtitle Lines (Optional)**:
   * Select any line(s) in the subtitles table (hold `Ctrl` or `Shift`).
   * Choose a specific voice from the toolbar and click **✓ Apply to Selected**.
6. **Step 2: Generate Dub & Export Video**:
   * Click **🚀 2. Generate Dub & Export Video**.
   * Progress is shown in the progress bar and real-time log terminal.
   * The finalized dubbed video is exported to `<video>_ai_dub/output/`.

### Tab 1: Redub selected lines

Select subtitle rows with Ctrl or Shift and click **Toggle Redub**. A check in **Redub** queues the row for the next **Generate Dub** or **Batch Dubbing** run. Click again with all selected rows checked to cancel. Ctrl+A still selects all rows.

The project saves each request immediately and clears it after the replacement audio is ready. Existing projects default to no requests. When adjacent rows share one recording, marking any of them regenerates the entire block once. Other valid cached recordings are reused, even for identical dialogue elsewhere.

### Tab 1: Batch Dubbing

Enable **Check Existing Dubs** next to **Dynamic Characters** to include videos that Batch Dubbing would normally skip. The app checks the active dialogue WAV files and any available raw recordings for silence, unreadable audio and implausibly short speech. It keeps healthy exports and rebuilds missing, outdated or invalid blocks before exporting a repaired video. Keep **Force re-analyze characters** off to reuse saved voices. New and changed videos still follow the normal batch workflow.

The check uses project recordings. It does not transcribe speech or inspect the finished video soundtrack. With **Generate Dub**, the option also checks available raw recordings and the video is exported as usual.
To dub multiple episodes or clips at once:
1. Place all your video files and their corresponding `.srt` files in the same folder.
   * Example: `episode_01.mkv` and `episode_01.srt` (or `episode_01.ja.srt`, `episode_01.cs.srt`).
2. Open the studio, select one of the videos, configure your desired language and voices.
3. Click **🚀 Batch Dubbing (Folder)**.
4. The studio iterates through all video pairs automatically, skipping any that are already up to date.

Batch dubbing reuses each project's saved characters, manual voice assignments and source audio track. The current character detection settings apply to new projects. **Force re-analyze characters** replaces the saved assignments for the next run, including every video in a batch. The checkbox resets when the run starts.

---

### Tab 2: Text Narration & Multi-Voice Speech

#### Single Text Narration
1. Choose your language in **Language** (`English`, `Czech`, `Slovak`, `Japanese`, etc.).
2. Choose a **Default Voice** and speech **Speed**.
3. Type or paste text into the main text box, or click **📂 Load from File (.txt / .srt)**.
4. Sentences appear automatically in the **Multi-Voice Phrase Assignment** table.
5. Highlight individual sentences with `Ctrl` or `Shift`, select different voices, and click **✓ Apply to Selected**.
6. Click **🎙️ Generate Speech (MP3 160 kbps)**.
7. Click **▶ Play Generated MP3** or **💾 Save MP3 As...** to export your audio.

#### Multi-File Dubbing (`.txt` / `.srt`)
1. Select **📁 Multi-File Dubbing** in the mode switcher at the top of Tab 2 (switching modes preserves all your current work in memory).
2. All `.txt` and `.srt` files in the current directory are listed automatically (check **Recursive Scan** + **🔄 Rescan Files** if you want to include subdirectories).
3. Toggle which files to dub using the **Dub?** column (`☑ Yes` / `☐ No`, click or press `Space`).
4. Assign a voice per file using **File Voice** + **✓ Apply to File(s)** (every file defaults to `M5` from `SUPERTONIC_MALE_RANKED`).
5. Click any file to view its sentences below; use `Shift` / `Ctrl` to select specific sentences and assign row-level voice overrides (**✓ Apply to Selected Rows**). Row-level overrides have priority and are preserved even if you later change the file-level voice. Use **↺ Reset Selected to File Default** or **↺ Reset All Rows of File** to revert.
6. Click **🎙️ Generate Multi-File Dubbing (Zero-Click Auto-Save)** — all dubbed MP3s are automatically saved to the root directory as `<filename>_%Y%m%d_%H%M%S.mp3`.

---

### 🧬 Custom Voice Cloning (`voices/` Folder)

To clone any real person or character voice:
1. Drop a clean audio clip (`3` to `15` seconds) of the person speaking into the `./voices/` directory:
   * Supported formats: `.wav`, `.mp3`, `.flac`, `.m4a`.
   * Example: `voices/gandalf.mp3`.
2. *(Optional but Recommended)* Create a companion text file with the exact same basename:
   * Example: `voices/gandalf.txt` containing: `You shall not pass!`
   * If you don't provide a `.txt` file, the studio will automatically transcribe the audio using Whisper on first use and save the companion `.txt` for you.
3. Your custom voice will immediately appear in all voice dropdowns prefixed with `🧬 [Clone]`.

---

## 🛠️ Performance & CPU Optimizations

* **Zero Idle CPU**: ONNX Runtime thread spinning is disabled (`session.intra_op.allow_spinning = 0`), ensuring `0%` CPU utilization when idle.
* **OpenMP / Thread Limits**: Threads are throttled (`OMP_WAIT_POLICY=PASSIVE`, `OMP_NUM_THREADS=4`) to prevent background thread starvation.
* **VRAM Management**: Automatic CUDA memory cleanup (`torch.cuda.empty_cache()` and `gc.collect()`) between separation, diarization, and synthesis steps.

---

## ⚖️ Disclaimer & Educational / Research Purpose

> [!IMPORTANT]
> **Research & Boundary Testing Only**:
> This software was developed solely as an experimental project to research and test the practical capabilities and limits of modern AI in automated **audio-to-audio dubbing** and **text-to-audio voice synthesis**.
>
> **No Malicious Intent**:
> This project was created strictly for legitimate educational, creative, localization, and academic exploration. It was **not** created, designed, or intended for any harmful, deceptive, or malicious purposes (such as unauthorized voice cloning, deepfakes, impersonation, fraud, defamation, or misleading media).
>
> **Limitation of Liability**:
> The author and contributors accept **no responsibility or liability** whatsoever for any misuse, unlawful conduct, or damages resulting from the use of this software or any media generated with it. By using this tool, the user agrees that:
> 1. You are solely responsible for ensuring you have all required legal rights, consents, or copyright permissions for any media, video, audio, or reference voices processed.
> 2. You will strictly adhere to all applicable local, national, and international laws, intellectual property rights, and privacy regulations regarding voice likeness and data protection.

---

## 📄 License

This project is open-source under the MIT License.

