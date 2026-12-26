"""
CLI Text-to-Speech Generator (Tab 2 Only)
-----------------------------------------
Standalone procedural CLI entry point for Tab 2 text narration & multi-file
.txt/.srt/.vtt speech synthesis. Strictly text-to-speech only (no video dubbing).

Examples:
    python cli_text_tts.py --list-voices --lang cs
    python cli_text_tts.py --text "Ahoj, toto je test." --lang sk --voice M5
    python cli_text_tts.py --input test1.txt test2.txt --lang cs --voice F1 --clone-model chatterbox --json
    python cli_text_tts.py --dir . --recursive --lang cs --voice higgs --sentences-per-chunk 2
    python cli_text_tts.py --text "Prvni veta. Druha veta. Treti veta." --lang cs --voice M5 --voice-override "2=F1"
"""

import os
import re
import sys
import json
import time
import argparse

from modules.config import (
    SCRIPT_DIR, SUPERTONIC_MALE_RANKED
)
from modules.audio_utils import get_narration_voice_catalog
from modules.subtitles import extract_clean_text_from_srt, split_text_into_sentences_list
from modules.tts import DynamicDubbingEngine
from modules.narration_core import synthesize_narration_to_mp3


ALLOWED_TEXT_EXTENSIONS = (".txt", ".srt", ".vtt")
SUPPORTED_LANGUAGES = ("cs", "sk", "ja", "en", "de", "pl")
SUPPORTED_CLONE_MODELS = ("higgs", "chatterbox", "xtts")
EXCLUDED_SCAN_DIRS = ("output_narration", "speaker_profiles", "__pycache__", "voices")


def validate_safe_path(target_path, base_dir=SCRIPT_DIR):
    """
    Validates that target_path resolves strictly inside base_dir (path traversal guard).
    """
    real_base = os.path.realpath(base_dir)
    real_target = os.path.realpath(target_path)
    try:
        common = os.path.commonpath([real_base, real_target])
    except ValueError as exc:
        raise ValueError(f"Invalid path '{target_path}': {exc}") from exc
    if common != real_base:
        raise ValueError(
            f"Path '{target_path}' resolves outside the allowed workspace directory '{real_base}'."
        )
    return real_target


def resolve_cli_voice(voice_arg, lang_code):
    """
    Resolves a CLI --voice argument (ID, model type, short name, or full label)
    to (voice_label, voice_info).
    Defaults to SUPERTONIC_MALE_RANKED[0] (e.g. M5) if voice_arg is omitted.
    """
    catalog, voice_map = get_narration_voice_catalog(lang_code)
    if not catalog:
        raise RuntimeError("No TTS voices are available.")

    query = (voice_arg or "").strip()
    if not query:
        default_id = SUPERTONIC_MALE_RANKED[0] if SUPERTONIC_MALE_RANKED else "M5"
        for label, info in voice_map.items():
            if info.get("type") == "supertonic" and info.get("voice_id") == default_id:
                return label, info
        first_label = catalog[0]
        return first_label, voice_map[first_label]

    # 1. Exact label match
    if query in voice_map:
        return query, voice_map[query]

    q_lower = query.lower()
    q_stem = os.path.splitext(q_lower)[0]

    # 2. Exact voice_id match (e.g., "M5", "cs-CZ-AntoninNeural", "custom_name")
    for label, info in voice_map.items():
        raw_vid = info.get("voice_id")
        if raw_vid is None:
            continue
        vid = str(raw_vid).lower()
        if vid == q_lower or vid == q_stem:
            return label, info

    # 3. Exact type match for direct local model entries (e.g. "higgs", "chatterbox")
    for label, info in voice_map.items():
        v_type = str(info.get("type", "")).lower()
        if v_type in ("higgs", "chatterbox") and v_type == q_lower:
            return label, info

    # 4. Case-insensitive substring match against label or voice_id
    for label, info in voice_map.items():
        raw_vid = info.get("voice_id")
        vid = str(raw_vid).lower() if raw_vid is not None else ""
        if q_lower in label.lower() or (vid and q_lower in vid):
            return label, info

    raise ValueError(
        f"Voice '{voice_arg}' not found for language '{lang_code}'. "
        f"Run with --list-voices --lang {lang_code} to see available voices."
    )


def parse_voice_overrides(override_specs, lang_code):
    """
    Parses a list of per-sentence voice override strings formatted as '<indices>=<voice>'.
    Indices are 1-based integers or inclusive ranges (e.g. '1,3-5=F1', '2=chatterbox').
    Returns dict mapping 1-based sentence index -> (voice_label, voice_info).
    """
    overrides = {}
    for spec in (override_specs or []):
        if "=" not in spec:
            raise ValueError(
                f"Invalid --voice-override format '{spec}'. Expected '<indices>=<voice>' (e.g. '1,3-5=F1')."
            )
        idx_part, voice_part = spec.split("=", 1)
        idx_part = idx_part.strip()
        voice_part = voice_part.strip()
        if not idx_part or not voice_part:
            raise ValueError(
                f"Invalid --voice-override format '{spec}'. Both indices and voice must be non-empty."
            )

        resolved = resolve_cli_voice(voice_part, lang_code)
        for token in idx_part.split(","):
            tok = token.strip()
            if not tok:
                raise ValueError(f"Empty index token in --voice-override '{spec}'.")
            if "-" in tok:
                bounds = tok.split("-", 1)
                try:
                    start_i = int(bounds[0].strip())
                    end_i = int(bounds[1].strip())
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid index range '{tok}' in --voice-override '{spec}'."
                    ) from exc
                if start_i < 1 or end_i < 1 or start_i > end_i:
                    raise ValueError(
                        f"Invalid index range '{tok}' in --voice-override '{spec}'. Indices must be >= 1 and start <= end."
                    )
                for idx in range(start_i, end_i + 1):
                    overrides[idx] = resolved
            else:
                try:
                    idx = int(tok)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid sentence index '{tok}' in --voice-override '{spec}'."
                    ) from exc
                if idx < 1:
                    raise ValueError(
                        f"Invalid sentence index '{tok}' in --voice-override '{spec}'. Indices must be >= 1."
                    )
                overrides[idx] = resolved
    return overrides


def scan_cli_text_files(directory, recursive=False):
    """
    Scans a workspace directory for .txt, .srt, and .vtt files, skipping
    internal project folders and cache/requirement files.
    """
    safe_dir = validate_safe_path(directory, SCRIPT_DIR)
    if not os.path.isdir(safe_dir):
        raise FileNotFoundError(f"Directory not found: {directory}")

    def _is_ignored_file(fname):
        lower = fname.lower()
        return (
            lower == "requirements.txt"
            or lower.startswith("chunk_")
            or lower.endswith("_cache.txt")
        )

    results = []
    if recursive:
        for root_dir, dirnames, files in os.walk(safe_dir):
            rel = os.path.relpath(root_dir, safe_dir)
            if rel != ".":
                parts = rel.split(os.sep)
                if any(p.startswith(".") or p in EXCLUDED_SCAN_DIRS for p in parts):
                    dirnames[:] = []
                    continue
            dirnames[:] = sorted(
                d for d in dirnames if not d.startswith(".") and d not in EXCLUDED_SCAN_DIRS
            )
            for fname in sorted(files):
                if fname.lower().endswith(ALLOWED_TEXT_EXTENSIONS) and not _is_ignored_file(fname):
                    results.append(os.path.join(root_dir, fname))
    else:
        for fname in sorted(os.listdir(safe_dir)):
            full_p = os.path.join(safe_dir, fname)
            if (
                os.path.isfile(full_p)
                and fname.lower().endswith(ALLOWED_TEXT_EXTENSIONS)
                and not _is_ignored_file(fname)
            ):
                results.append(full_p)

    return results


def extract_sentences_from_input(raw_text=None, file_path=None, sentences_per_chunk=1):
    """
    Extracts clean sentences from either raw text or a .txt/.srt/.vtt file.
    Strictly rejects non-text/video files.
    """
    if file_path is not None:
        safe_path = validate_safe_path(file_path, SCRIPT_DIR)
        if not os.path.isfile(safe_path):
            raise FileNotFoundError(f"Input file not found: {file_path}")

        ext = os.path.splitext(safe_path)[1].lower()
        if ext not in ALLOWED_TEXT_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}' for '{file_path}'. "
                f"This CLI only supports text/subtitle files ({', '.join(ALLOWED_TEXT_EXTENSIONS)}), not video/audio."
            )

        if ext in (".srt", ".vtt"):
            clean_text = extract_clean_text_from_srt(safe_path)
        else:
            with open(safe_path, "r", encoding="utf-8-sig", errors="replace") as f:
                content = f.read()
            if "-->" in content or re.search(
                r"\d+\s*\n\d{2}:\d{2}:\d{2}[,\.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[,\.]\d{3}",
                content
            ):
                clean_text = extract_clean_text_from_srt(content)
            else:
                clean_text = content
    else:
        content = raw_text or ""
        if "-->" in content or re.search(
            r"\d+\s*\n\d{2}:\d{2}:\d{2}[,\.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[,\.]\d{3}",
            content
        ):
            clean_text = extract_clean_text_from_srt(content)
        else:
            clean_text = content

    return split_text_into_sentences_list(clean_text, sentences_per_chunk=sentences_per_chunk)


def build_output_mp3_path(base_name, explicit_output=None):
    """
    Builds the output MP3 path in SCRIPT_DIR with timestamp, or validates an explicit path.
    """
    if explicit_output:
        safe_out = validate_safe_path(explicit_output, SCRIPT_DIR)
        if not safe_out.lower().endswith(".mp3"):
            safe_out += ".mp3"
        parent = os.path.dirname(safe_out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return safe_out

    ts = time.strftime("%Y%m%d_%H%M%S")
    clean_base = re.sub(r"[^\w\-]+", "_", base_name).strip("_") or "narration"
    return os.path.join(SCRIPT_DIR, f"{clean_base}_{ts}.mp3")


def synthesize_sentences_to_mp3(
    sentences,
    lang_code,
    voice_label,
    voice_info,
    speed,
    pause_sec,
    output_mp3_path,
    disable_chunks=True,
    log_cb=print,
    clone_model="higgs",
    active_engine=None,
    voice_overrides=None
):
    """
    Synthesizes a list of sentences into a single normalized 160 kbps MP3 file
    via the shared Tab 2 narration core.
    """
    non_empty = [s for s in sentences if s and s.strip()]
    overrides = voice_overrides or {}
    sentence_items = []
    for idx, text in enumerate(non_empty, start=1):
        v_label, v_info = overrides.get(idx, (voice_label, voice_info))
        sentence_items.append({
            "text": text,
            "voice_label": v_label,
            "voice_info": v_info
        })

    final_mp3, dur, _ = synthesize_narration_to_mp3(
        sentence_items=sentence_items,
        lang_code=lang_code,
        output_mp3_path=output_mp3_path,
        speed=speed,
        pause_sec=pause_sec,
        disable_chunks=disable_chunks,
        active_engine=active_engine,
        log_cb=log_cb,
        log_prefix="[CLI-TTS]",
        clone_model=clone_model
    )
    return final_mp3, dur


def print_available_voices(lang_code, as_json=False):
    """
    Prints all available Supertonic, Edge, direct local models, and custom cloned voices for lang_code.
    """
    catalog, voice_map = get_narration_voice_catalog(lang_code)
    if as_json:
        payload = {
            "lang": lang_code,
            "voices": [
                {
                    "label": label,
                    "type": voice_map[label].get("type"),
                    "voice_id": voice_map[label].get("voice_id") or voice_map[label].get("type")
                }
                for label in catalog
            ]
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"Available voices for language '{lang_code}':")
    for label in catalog:
        info = voice_map[label]
        vid = info.get("voice_id") or info.get("type")
        print(f"  - {vid}  ({info.get('type')}) -> {label}")


def parse_cli_args(argv=None):
    """
    Parses command-line arguments for Tab 2 text-to-speech CLI.
    """
    parser = argparse.ArgumentParser(
        description="CLI Text-to-Speech Generator (Tab 2 only: text, .txt, .srt, .vtt -> MP3). Video dubbing is not supported."
    )
    parser.add_argument("-t", "--text", type=str, help="Direct text string to synthesize.")
    parser.add_argument(
        "-i", "--input", nargs="+",
        help="One or more .txt, .srt, or .vtt files inside the workspace."
    )
    parser.add_argument(
        "--dir", type=str, default=None,
        help="Scan a directory inside the workspace for .txt, .srt, and .vtt files."
    )
    parser.add_argument(
        "--recursive", action="store_true",
        help="Recursively scan subdirectories when using --dir (disabled by default)."
    )
    parser.add_argument(
        "-l", "--lang", type=str, default="cs", choices=SUPPORTED_LANGUAGES,
        help="Target language code (default: cs)."
    )
    parser.add_argument(
        "-v", "--voice", type=str, default="",
        help="Voice ID, model type (higgs, chatterbox), or label (e.g. M5, F1, cs-CZ-AntoninNeural, or custom clone name). Defaults to M5."
    )
    parser.add_argument(
        "--clone-model", type=str, default="higgs", choices=SUPPORTED_CLONE_MODELS,
        help="Backend model used for custom cloned reference voices from ./voices/ (default: higgs)."
    )
    parser.add_argument(
        "--sentences-per-chunk", type=int, default=1,
        help="Number of sentences to merge per synthesis chunk (default: 1)."
    )
    parser.add_argument(
        "--voice-override", action="append", default=[],
        help="Per-sentence voice override formatted as '<indices>=<voice>' (e.g. '1,3-5=F1'). May be repeated."
    )
    parser.add_argument(
        "-s", "--speed", type=float, default=1.0,
        help="Speech speed multiplier (default: 1.0)."
    )
    parser.add_argument(
        "--pause", type=float, default=0.05,
        help="Silence pause between sentences in seconds (default: 0.05)."
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help="Optional output .mp3 path (only for single --text or single --input). Defaults to auto-saved timestamped MP3 in root."
    )
    parser.add_argument(
        "--list-voices", action="store_true",
        help="List available voices for --lang and exit."
    )
    parser.add_argument(
        "--keep-chunks", action="store_true",
        help="Keep persistent chunk_*.wav/txt cache files in output_narration/ (disabled by default)."
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Alias: chunk files are already disabled by default unless --keep-chunks is passed."
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Print machine-readable JSON summary to stdout (logs go to stderr)."
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress progress logs."
    )
    return parser.parse_args(argv)


def main(argv=None):
    """
    Main procedural CLI entry point.
    """
    args = parse_cli_args(argv)
    lang_code = args.lang.lower()

    if args.list_voices:
        print_available_voices(lang_code, as_json=args.json)
        return 0

    if args.sentences_per_chunk < 1:
        sys.stderr.write("Error: --sentences-per-chunk must be >= 1.\n")
        return 2

    input_modes = sum(bool(x) for x in (args.text, args.input, args.dir))
    if input_modes == 0:
        sys.stderr.write("Error: Provide --text, --input (.txt/.srt/.vtt), or --dir, or use --list-voices.\n")
        return 2

    if input_modes > 1:
        sys.stderr.write("Error: Provide only one of --text, --input, or --dir.\n")
        return 2

    def log_cb(msg):
        if args.quiet:
            return
        stream = sys.stderr if args.json else sys.stdout
        stream.write(str(msg) + "\n")
        stream.flush()

    try:
        voice_label, voice_info = resolve_cli_voice(args.voice, lang_code)
        voice_overrides = parse_voice_overrides(args.voice_override, lang_code)
        results = []

        disable_chunks = (not args.keep_chunks) or args.no_cache

        if args.text:
            sentences = extract_sentences_from_input(
                raw_text=args.text,
                sentences_per_chunk=args.sentences_per_chunk
            )
            out_path = build_output_mp3_path(f"narration_{lang_code}", args.output)
            final_mp3, dur = synthesize_sentences_to_mp3(
                sentences=sentences,
                lang_code=lang_code,
                voice_label=voice_label,
                voice_info=voice_info,
                speed=args.speed,
                pause_sec=args.pause,
                output_mp3_path=out_path,
                disable_chunks=disable_chunks,
                log_cb=log_cb,
                clone_model=args.clone_model,
                voice_overrides=voice_overrides
            )
            results.append({
                "source": "inline_text",
                "output": final_mp3,
                "duration_sec": round(dur, 2),
                "sentences": len(sentences)
            })
            log_cb(f"[CLI-TTS] Done ({dur:.1f} s): {final_mp3}")
        else:
            if args.dir:
                input_files = scan_cli_text_files(args.dir, recursive=args.recursive)
                if not input_files:
                    raise FileNotFoundError(
                        f"No supported text/subtitle files ({', '.join(ALLOWED_TEXT_EXTENSIONS)}) found in '{args.dir}'."
                    )
            else:
                input_files = list(args.input)

            if args.output and len(input_files) > 1:
                sys.stderr.write("Error: --output cannot be used with multiple input files.\n")
                return 2

            shared_engine = None
            if len(input_files) > 1:
                shared_engine = DynamicDubbingEngine(target_lang=lang_code, engine_type="supertonic")

            try:
                for file_path in input_files:
                    sentences = extract_sentences_from_input(
                        file_path=file_path,
                        sentences_per_chunk=args.sentences_per_chunk
                    )
                    if not sentences and len(input_files) > 1:
                        log_cb(f"[CLI-TTS] Skipping empty file: {file_path}")
                        continue
                    base_name = os.path.splitext(os.path.basename(file_path))[0]
                    out_path = build_output_mp3_path(base_name, args.output)
                    final_mp3, dur = synthesize_sentences_to_mp3(
                        sentences=sentences,
                        lang_code=lang_code,
                        voice_label=voice_label,
                        voice_info=voice_info,
                        speed=args.speed,
                        pause_sec=args.pause,
                        output_mp3_path=out_path,
                        disable_chunks=disable_chunks,
                        log_cb=log_cb,
                        clone_model=args.clone_model,
                        active_engine=shared_engine,
                        voice_overrides=voice_overrides
                    )
                    results.append({
                        "source": os.path.realpath(file_path),
                        "output": final_mp3,
                        "duration_sec": round(dur, 2),
                        "sentences": len(sentences)
                    })
                    log_cb(f"[CLI-TTS] Done ({dur:.1f} s): {final_mp3}")
            finally:
                if shared_engine is not None:
                    shared_engine.unload_model()

        if args.json:
            print(json.dumps({
                "status": "ok",
                "lang": lang_code,
                "voice": voice_info.get("voice_id") or voice_info.get("type"),
                "voice_type": voice_info.get("type"),
                "clone_model": args.clone_model,
                "sentences_per_chunk": args.sentences_per_chunk,
                "outputs": results
            }, ensure_ascii=False, indent=2))

        return 0
    except Exception as exc:
        if args.json:
            print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            sys.stderr.write(f"[CLI-TTS Error] {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
