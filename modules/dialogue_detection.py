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


def whisper_path(size, log):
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
    if size != "small":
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
        path = pyannote_path(log)
        segmentation = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        log("[Dialogue] Pyannote segmentation active on CPU.")
    except Exception as exc:
        log(f"[Dialogue] Pyannote unavailable ({exc}). Overlap detection disabled.")
    for size in ("small", "medium"):
        try:
            path = whisper_path(size, log)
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
            if choice is None:
                continue
            _, who, ranges, count, confidence = choice
            clip = np.concatenate([audio[round(a*RATE):round(b*RATE)] for a, b in ranges])[:5*RATE]
            clip, _, ratio = extract(clip, RATE, vad_model=vad)
            seconds = len(clip) / RATE
            if seconds < .18 or ratio <= 0 or np.mean(clip**2) < 1e-7:
                continue
            verified = count >= 3 and confidence >= .75
            acoustic = whisper is None and (labels is not None or vad is not None)
            reliable = seconds >= 1.5 and (ratio >= .70 or vad is None) and (verified or acoustic)
            # Do not let competing solo voices in a single cue train a profile.
            if len({t[2] for t in turns}) > 1:
                reliable = False
            line.update(speech_ratio=float(ratio), speech_seconds=seconds,
                        verified_words=count, word_confidence=confidence)
            samples.append(dict(index=i, clip=clip.copy(), seconds=seconds, strong=reliable,
                                eligible=(confidence >= .6 or acoustic) and seconds >= .6
                                and (vad is None or ratio >= .4)
                                and len({t[2] for t in turns}) == 1,
                                window=offset, who=who, conflicts=conflicts))
    log(f"[Dialogue] {len(samples)} usable lines, {sum(s['strong'] for s in samples)} clean references.")
    return samples


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def incompatible(a, b):
    return (a["window"] == b["window"] and
            tuple(sorted((a["who"], b["who"]))) in a["conflicts"])


def cluster_references(refs):
    """Average-link cosine clustering with a soft gender penalty and hard overlap exclusions."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import pdist

    if len(refs) < 2:
        return [refs] if refs else []
    vectors = np.stack([r["vector"] for r in refs])
    probabilities = np.array([r["female"] for r in refs])[:, None]
    distances = pdist(vectors, "cosine")
    distances += .16 * pdist(probabilities, "sqeuclidean")
    groups = {i: [r] for i, r in enumerate(refs)}
    for k, (a, b, distance, _) in enumerate(linkage(distances, method="average")):
        if distance > .52:
            break
        a, b = int(a), int(b)
        if a not in groups or b not in groups:
            continue
        if any(incompatible(x, y) for x in groups[a] for y in groups[b]):
            continue
        groups[len(refs) + k] = groups.pop(a) + groups.pop(b)
    return list(groups.values())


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


def saved_match(vector, profiles, threshold):
    ranked = sorted(((float(vector @ unit(np.asarray(p["embedding"]))), j)
                     for j, p in enumerate(profiles)
                     if np.shape(p["embedding"]) == vector.shape), reverse=True)
    if not ranked or ranked[0][0] < threshold:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < .04:
        return None
    return profiles[ranked[0][1]]


def identify(samples, lines, limit, profiles, threshold, log):
    """Separate character identity from the limited set of output speaker slots."""
    refs = [s for s in samples if s["strong"]]
    short = [s for s in samples if s["eligible"] and not s["strong"]]
    if not refs:
        log("[Dialogue] No long references. Using shorter solo speech where available.")
    # Bound quadratic linkage memory and retain coverage across the entire film.
    if len(refs) > 2000:
        refs = [refs[i] for i in np.linspace(0, len(refs)-1, 2000, dtype=int)]
    groups = [voice_reference(group) for group in cluster_references(refs)]
    # A supporting character may never speak for 1.5 seconds at a time.
    # Require repeated evidence before promoting short lines alongside long ones.
    if len(short) > 1000:
        short = [short[i] for i in np.linspace(0, len(short)-1, 1000, dtype=int)]
    for group in cluster_references(short):
        if refs and len(group) < 2 and not saved_match(group[0]["vector"], profiles, threshold):
            continue
        candidate = voice_reference(group)
        if all(float(candidate["center"] @ g["center"]) < .44 or
               any(incompatible(x, y) for x in group for y in g["members"]) for g in groups):
            groups.append(candidate)
    if not groups and samples:
        log("[Dialogue] Insufficient reference speech. No automatic voice training.")
    ordered = rank_groups(groups, lines) if groups else []
    matched = {}
    membership = {}
    reserved = {p["name"] for p in profiles}
    slots = []
    number = 0
    for i, g in enumerate(ordered):
        g["id"] = f"Identity_{i+1:03d}"
        profile = saved_match(g["center"], profiles, threshold)
        if profile:
            name = profile["name"]
            if not any(incompatible(x, y) for other in ordered[:i] if other.get("slot") == name
                       for x in g["members"] for y in other["members"]):
                g["slot"] = name
                matched[name] = profile
        if "slot" not in g and len(slots) < limit:
            number += 1
            while f"Speaker_{number:02d}" in reserved:
                number += 1
            g["slot"] = f"Speaker_{number:02d}"
            slots.append(g)
        if "slot" not in g:
            # Sharing a voice must never change that voice's reference statistics.
            target = max(slots, key=lambda t: float(t["center"] @ g["center"])
                         - .5 * abs(t["female"] - g["female"]))
            g["slot"] = target["slot"]
            g["overflow"] = True
        for s in g["members"]:
            membership[s["index"]] = g
        if not g.get("overflow"):
            for s in g["clean"]:
                lines[s["index"]]["voice_reference"] = True

    for s in samples:
        line = lines[s["index"]]
        g = membership.get(s["index"])
        if g is None:
            scores = sorted(((match_score(s, ref), j) for j, ref in enumerate(ordered)
                             if not any(incompatible(s, other) for other in ref["members"])),
                            reverse=True)
            if not scores:
                continue
            g = ordered[scores[0][1]]
            line["speaker_uncertain"] = (scores[0][0] < .4 or
                                         (len(scores) > 1 and scores[0][0]-scores[1][0] < .06))
        line.update(speaker=g["slot"], detected_identity=g["id"])
    log(f"[Dialogue] {len(ordered)} identities, {len(slots)} automatic voices, {len(matched)} saved profiles.")
    return matched

