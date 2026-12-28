"""Offline subtitle-guided dialogue extraction and speaker identification."""
import re
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 16000
WINDOW = 10
PAIRS = {4: (1, 2), 5: (1, 3), 6: (2, 3)}
PYANNOTE_REPO = "onnx-community/pyannote-segmentation-3.0"


def local_onnx(repo):
    """Prefer a project-local export, then the existing offline model cache."""
    root = Path(__file__).resolve().parents[1]
    path = (root / "models" / repo.split("/")[-1] / "onnx" / "model.onnx").resolve()
    if path.is_relative_to(root) and path.is_file():
        return str(path)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, "onnx/model.onnx", local_files_only=True, token=False)


def pyannote_path(log):
    """Download only the public segmentation export on a confirmed cache miss."""
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        return local_onnx(PYANNOTE_REPO)
    except LocalEntryNotFoundError:
        from huggingface_hub import hf_hub_download
        log("[Dialogue] Downloading Pyannote segmentation from Hugging Face (6 MB)...")
        return hf_hub_download(PYANNOTE_REPO, "onnx/model.onnx", token=False)


def whisper_path(size, log, *, local_only=False):
    """Fetch missing Small files once and keep Medium strictly cache-only."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    repo = f"Systran/faster-whisper-{size}"
    required = ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"]
    try:
        path = snapshot_download(repo, local_files_only=True, token=False)
    except LocalEntryNotFoundError:
        path = None
    if path and all((Path(path) / name).is_file() for name in required):
        return path
    if local_only or size != "small":
        raise FileNotFoundError(f"No complete local copy of {repo}")
    log("[Dialogue] Downloading missing Whisper Small files from Hugging Face (up to 486 MB)...")
    path = snapshot_download(repo, allow_patterns=required, max_workers=1, token=False)
    if not all((Path(path) / name).is_file() for name in required):
        raise FileNotFoundError("Incomplete Whisper Small download")
    return path


def load_verifier(path, size, log, device):
    from faster_whisper import WhisperModel
    precision = "float16" if device == "cuda" else "int8"
    model = WhisperModel(path, device=device, compute_type=precision,
                         cpu_threads=2, local_files_only=True)
    log(f"[Dialogue] Whisper {size} word verification active on {device.upper()} ({precision.upper()}).")
    return dict(model=model, path=path, size=size, device=device)


def preferred_verifier(path, size, log):
    try:
        import ctranslate2
        if (ctranslate2.get_cuda_device_count() > 0 and
                "float16" in ctranslate2.get_supported_compute_types("cuda")):
            return load_verifier(path, size, log, "cuda")
    except Exception as exc:
        log(f"[Dialogue] Whisper CUDA initialization failed ({exc}). Switching to CPU.")
    return load_verifier(path, size, log, "cpu")


def load_detectors(log):
    segmentation = whisper = None
    try:
        import onnxruntime as ort
        path = local_onnx(PYANNOTE_REPO)
        segmentation = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        log("[Dialogue] Pyannote segmentation active on CPU.")
    except Exception as exc:
        log(f"[Dialogue] Pyannote unavailable ({exc}). Overlap detection disabled.")
    for size in ("small", "medium"):
        try:
            path = whisper_path(size, log, local_only=True)
            whisper = preferred_verifier(path, size, log)
            break
        except Exception as exc:
            log(f"[Dialogue] Whisper {size} unavailable ({exc}).")
    if whisper is None:
        log("[Dialogue] Word verification unavailable. Using acoustic evidence only.")
    return segmentation, whisper


def speaker_frames(model, audio):
    inp = model.get_inputs()[0]
    batch = audio[None, None, :] if len(inp.shape) == 3 else audio[None, :]
    scores = model.run(None, {inp.name: batch})[0][0]
    if scores.ndim != 2 or scores.shape[1] != 7 or not np.isfinite(scores).all():
        raise ValueError("Expected seven finite Pyannote powerset scores per frame")
    return scores.argmax(axis=1)


def spoken_text(text):
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>|\{[^}]*\}", "", text)
    letters = "".join(c for c in text.casefold() if c.isalnum())
    return bool(letters) and not re.fullmatch(r"h?([aoue])\1{2,}h*", letters)


def recognize_words(verifier, audio, log):
    """CUDA libraries can fail on the first inference even after a successful load."""
    try:
        return transcribe_words(verifier["model"], audio)
    except Exception as exc:
        if verifier["device"] != "cuda":
            raise
        log(f"[Dialogue] Whisper CUDA inference failed ({exc}). Retrying this window on CPU.")
    del verifier["model"]
    verifier.update(load_verifier(verifier["path"], verifier["size"], log, "cpu"))
    return transcribe_words(verifier["model"], audio)


def transcribe_words(model, audio):
    lines, _ = model.transcribe(audio, word_timestamps=True, beam_size=1,
                                condition_on_previous_text=False, vad_filter=False)
    return [(w.start, w.end, w.probability) for line in lines
            if line.no_speech_prob < 0.6 for w in line.words or ()
            if w.end > w.start and spoken_text(w.word) and w.probability >= 0.4]


def clean_turns(labels, start, end):
    """Keep contiguous solo turns only. Local speaker numbers expire with this window."""
    if labels is None:
        return [(start, end, 0)]
    step = WINDOW / len(labels)
    bounds = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)]
    turns = []
    for a, b in zip(bounds, bounds[1:]):
        who = int(labels[a])
        left, right = max(start, a * step), min(end, b * step)
        if who in (1, 2, 3) and right - left >= 0.18:
            turns.append((left, right, who))
    return turns


def select_turn(turns, words):
    """Choose one dominant speaker for the existing subtitle without changing its timing."""
    choices = []
    for a, b, who in turns:
        if words is None:
            choices.append((b - a, who, [(a, b)], 0, 0.0))
            continue
        hits = [(max(a, s), min(b, e), p) for s, e, p in words
                if a <= (s + e) / 2 < b]
        if not hits:
            continue
        ranges = []
        for s, e, _ in hits:
            left, right = max(a, s - .04), min(b, e + .04)
            if ranges and left <= ranges[-1][1]:
                ranges[-1] = (ranges[-1][0], max(right, ranges[-1][1]))
            else:
                ranges.append((left, right))
        choices.append((sum((e-s)*p for s, e, p in hits), who, ranges,
                        len(hits), float(np.mean([p for _, _, p in hits]))))
    return max(choices, default=None, key=lambda x: x[0])


def read_window(source, offset, resample):
    source.seek(round(offset * source.samplerate))
    data = source.read(WINDOW * source.samplerate, dtype="float32")
    data = resample(data, source.samplerate)[:WINDOW * RATE]
    return np.pad(data, (0, WINDOW * RATE - len(data)))


def dialogue_samples(audio_path, segments, vad, extract, resample, log):
    """Read bounded ten-second windows shared by nearby subtitle lines."""
    model, whisper = load_detectors(log)
    samples = []
    try:
        with sf.SoundFile(audio_path) as source:
            duration = len(source) / source.samplerate
            offset = None
            order = sorted(range(len(segments)), key=lambda j: segments[j]["start"])
            for pos, i in enumerate(order):
                if pos and pos % 100 == 0:
                    log(f"[Dialogue] Checked {pos}/{len(order)} subtitle lines.")
                line = segments[i]
                start, end = max(0., float(line["start"])), min(duration, float(line["end"]))
                # Do not use the same boundary words to identify two consecutive cues.
                if pos:
                    previous = float(segments[order[pos-1]]["end"])
                    if start < previous < end:
                        start = (start + previous) / 2
                if pos + 1 < len(order):
                    following = float(segments[order[pos+1]]["start"])
                    if start < following < end:
                        end = (end + following) / 2
                if end - start < .18 or ("text" in line and not spoken_text(line["text"])):
                    continue
                if offset is None or end > offset + WINDOW:
                    offset = max(0., min(start - .3, duration - WINDOW))
                    audio = read_window(source, offset, resample)
                    labels = words = None
                    checked = False
                    conflicts = set()
                    if model is not None:
                        try:
                            labels = speaker_frames(model, audio)
                            conflicts = {pair for code, pair in PAIRS.items()
                                         if np.count_nonzero(labels == code) * WINDOW >= .12 * len(labels)}
                        except Exception as exc:
                            log(f"[Dialogue] Segmentation failed ({exc}). Continuing without it.")
                            model = None
                turns = clean_turns(labels, start - offset, min(end - offset, WINDOW))
                if not turns:
                    continue
                if whisper is not None and not checked and (end-start >= .6 or len(turns) > 1):
                    checked = True
                    try:
                        words = recognize_words(whisper, audio, log)
                    except Exception as exc:
                        log(f"[Dialogue] Word verification failed ({exc}). Using acoustic evidence only.")
                        whisper = None
                choice = select_turn(turns, words)
                solo = len({t[2] for t in turns}) == 1
                # Missing word timestamps do not rule out speech. Keep solo VAD
                # evidence available for matching, never as a strong reference.
                if choice is None and solo and (vad is not None or labels is not None):
                    choice = select_turn(turns, None)
                if choice is None:
                    continue
                _, who, ranges, count, confidence = choice
                if solo and who:
                    # Retain the full solo turn across pauses and unaligned words.
                    ranges = [(a, b) for a, b, _ in turns]
                clip = np.concatenate([audio[round(a*RATE):round(b*RATE)] for a, b in ranges])[:5*RATE]
                clip, _, ratio = extract(clip, RATE, vad_model=vad)
                seconds = len(clip) / RATE
                if seconds < .18 or ratio <= 0 or np.mean(clip**2) < 1e-7:
                    continue
                verified = count >= 3 and confidence >= .75
                acoustic = whisper is None and (labels is not None or vad is not None)
                reliable = seconds >= 1.5 and (ratio >= .70 or vad is None) and (verified or acoustic)
                # Do not let competing solo voices in a single cue train a profile.
                if not solo:
                    reliable = False
                line.update(speech_ratio=float(ratio), speech_seconds=seconds,
                            verified_words=count, word_confidence=confidence)
                samples.append(dict(index=i, clip=clip.copy(), seconds=seconds, strong=reliable,
                                    eligible=(confidence >= .6 or acoustic) and seconds >= .6
                                    and (vad is None or ratio >= .4)
                                    and solo,
                                    solo=solo, window=offset, who=who, conflicts=conflicts))
        log(f"[Dialogue] {len(samples)} usable lines, {sum(s['strong'] for s in samples)} clean references.")
        return samples
    finally:
        del model, whisper
        from modules.audio_utils import clear_vram
        clear_vram()


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def cluster_references(refs):
    """Return bounded groups of compatible solo turns before profile assignment."""
    from modules.speaker_identification import reference_groups
    return [group["members"] for group in reference_groups(refs)]


def voice_reference(group):
    vectors = np.stack([r["vector"] for r in group])
    similarity = vectors @ unit(vectors.mean(axis=0))
    keep = similarity >= np.median(similarity) - .18
    center = unit(vectors[keep].mean(axis=0))
    clean = [r for r, valid in zip(group, keep) if valid]
    examples = sorted(clean, key=lambda r: r["seconds"], reverse=True)[:12]
    return dict(center=center, examples=np.stack([r["vector"] for r in examples]),
                female=float(np.median([r["female"] for r in clean])),
                clean=clean, members=group)


def match_score(sample, ref):
    scores = ref["examples"] @ sample["vector"]
    best = np.sort(scores)[-3:].mean()
    return float(.7 * (ref["center"] @ sample["vector"]) + .3 * best
                 - .16 * (ref["female"] - sample["female"])**2)


def rank_groups(groups, lines):
    stats = np.array([[sum(s["seconds"] for s in g["clean"]), len(g["clean"]),
                       len({int(lines[s["index"]]["start"] // 60) for s in g["clean"]})]
                      for g in groups])
    priority = (stats / stats.max(axis=0)) @ [.60, .25, .15]
    return [groups[i] for i in np.argsort(-priority, kind="stable")]


def identify(samples, lines, limit, profiles, threshold, log):
    """Recognize the full cast before applying the optional automatic voice limit."""
    from collections import Counter
    from modules.speaker_identification import identify_characters

    matched, identities = identify_characters(samples, lines, profiles, threshold, dynamic=limit is None)
    counts = Counter(line.get("detected_identity") for line in lines)
    unresolved = counts.pop(None, 0)
    if profiles:
        hits = sum(line.get("speaker") in matched for line in lines)
        log(f"[Profiles] Matched {len(matched)} of {len(profiles)} loaded profiles across {hits} lines.")
    automatic = [name for name in identities if name not in matched]
    slots = automatic[:limit]
    if len(automatic) > len(slots):
        # Automatic identities are ranked by speaking time, recurrence and scene coverage.
        # Never borrow a saved profile or let a secondary voice train the primary one.
        overflow = {}
        for name in automatic[limit:]:
            group = identities[name]
            overflow[name] = max(slots, key=lambda slot: (
                float(identities[slot]["center"] @ group["center"])
                - .5 * abs(identities[slot]["female"] - group["female"])))
        for line in lines:
            if line.get("speaker") in overflow:
                line.update(speaker=overflow[line["speaker"]], voice_reference=False, shared_voice=True)
    log(f"[Dialogue] {len(identities)} identities, {len(slots)} automatic voices, "
        f"{len(matched)} saved profiles.")
    log(f"[Dialogue] {sum(n == 1 for n in counts.values())} single-line identities, "
        f"{unresolved} lines without a reliable identity.")
    return matched

