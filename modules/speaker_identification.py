"""Profile-first speaker identification shared by fixed and dynamic casting."""
import numpy as np

from modules.dialogue_detection import match_score, rank_groups, unit, voice_reference


def spectral_envelope(clip):
    """Summarize the timbre of voiced 16 kHz frames independently of level."""
    frames = np.lib.stride_tricks.sliding_window_view(clip, 512)[::256]
    power = np.abs(np.fft.rfft(frames * np.hanning(512))) ** 2
    bands = np.unique(np.geomspace(2, 240, 40).round().astype(int))
    energy = np.add.reduceat(power, bands, axis=1)
    loudness = energy.sum(axis=1)
    logs = np.log(energy[loudness >= loudness.max() * .01] + 1e-8)
    return logs.mean(axis=0) - logs.mean()


def center_resemblyzer(samples, profiles):
    """Reduce the common positive offset in Resemblyzer's nonnegative embeddings.

    Apply the same translation to all clips and saved references. Bound the
    removed energy so a single dominant narrator retains a stable identity.
    Never change cached profile vectors.
    """
    refs = [s for s in samples if s["strong"] or s["eligible"]] or samples
    if not refs:
        return samples, profiles
    mean = np.mean([s["vector"] for s in refs], axis=0)
    energy = float(mean @ mean)
    fraction = min(.70, 1. - np.sqrt(max(0., 1. - .56 / max(energy, 1e-8))))
    offset = fraction * mean
    adjusted = [dict(s, vector=unit(s["vector"] - offset)) for s in samples]
    # Supplement the fallback encoder only for sufficiently diverse projects.
    # Saved profiles use the centered vectors without extra spectral features.
    if len(refs) >= 6 and energy < .72 and all("spectrum" in s for s in samples):
        baseline = np.mean([s["spectrum"] for s in refs], axis=0)
        for s in adjusted:
            s["profile_vector"] = s["vector"]
            timbre = unit(s["spectrum"] - baseline)
            s["vector"] = unit(np.concatenate((np.sqrt(.8) * s["vector"], np.sqrt(.2) * timbre)))
    saved = []
    for p in profiles:
        vector = np.asarray(p["embedding"]).ravel()
        if vector.shape == mean.shape and np.isfinite(vector).all() and np.linalg.norm(vector) > 1e-8:
            saved.append(dict(p, embedding=unit(unit(vector) - offset)))
    return adjusted, saved


def _profile_vote(vector, profiles, threshold):
    """Keep ambiguous near-ties out of both saved profiles."""
    scores = sorted(((float(vector @ p["embedding"]), i) for i, p in enumerate(profiles)),
                    reverse=True)
    if not scores or scores[0][0] < threshold:
        return None, False
    if len(scores) > 1 and scores[0][0] - scores[1][0] < .06:
        return None, True
    return profiles[scores[0][1]], False


def _conflicts(a, b):
    """Local speaker labels are meaningful only within one segmentation window."""
    if a["window"] != b["window"] or not a["who"] or not b["who"] or a["who"] == b["who"]:
        return False
    pair = tuple(sorted((a["who"], b["who"])))
    # Overlap is a hard exclusion. Allow exceptionally close solo turns to
    # recover from a local label change when there was no overlap.
    return (pair in a["conflicts"] or pair in b["conflicts"]
            or float(a["vector"] @ b["vector"]) < .78)


def _pitch(sample):
    hz = sample.get("pitch", 0.)
    return np.log2(hz) if 65. < hz < 350. and hz != 140. else np.nan


def _pitch_penalty(octaves):
    """Ignore small intonation changes and limit the cost of octave errors."""
    return np.clip((np.nan_to_num(octaves) - .25) * .24, 0., .16)


def _support_recurring_turns(samples, profiles, threshold):
    """Reduce short-turn noise using mutually similar, independently supported turns.

    Only the clustering vector changes. Keep the original encoder evidence
    for profile votes, and never propagate a second-hand match.
    """
    supported = []
    for start in range(0, len(samples), 512):
        block = samples[start:start + 512]
        if len(block) < 12:
            supported.extend(block)
            continue
        vectors = np.stack([s["vector"] for s in block])
        scores = vectors @ vectors.T
        np.fill_diagonal(scores, -1.)
        # Estimate the background similarity separately for each query. A
        # high baseline can otherwise turn a common recording into one voice.
        median = np.median(scores, axis=1)
        spread = np.median(np.abs(scores - median[:, None]), axis=1)
        floor = np.maximum(.19, median + 3.5 * spread)
        votes = [_profile_vote(s.get("profile_vector", s["vector"]), profiles, threshold)[0]
                 for s in block]
        neighbors = []
        for i, s in enumerate(block):
            nearest = np.argsort(-scores[i], kind="stable")[:10]
            neighbors.append({j for j in nearest if scores[i, j] >= floor[i]
                              and not _conflicts(s, block[j])
                              and not (votes[i] and votes[j] and votes[i] is not votes[j])})
        for i, s in enumerate(block):
            peers = [j for j in sorted(neighbors[i]) if i in neighbors[j]
                     and len(neighbors[i] & neighbors[j]) >= 2]
            if len(peers) >= 2:
                context = unit(np.average(vectors[peers], axis=0, weights=scores[i, peers]))
                s = dict(s, profile_vector=s.get("profile_vector", s["vector"]),
                         vector=unit(s["vector"] + .85 * context))
            supported.append(s)
    return supported


def _reference(samples):
    group = voice_reference(samples)
    group["profile_center"] = unit(np.mean([s.get("profile_vector", s["vector"])
                                           for s in group["clean"]], axis=0))
    pitches = [p for s in group["clean"] if np.isfinite(p := _pitch(s))]
    group["pitch"] = float(np.median(pitches)) if pitches else np.nan
    return group


def _continuation(a, b, lines):
    """Reward continuation only for neighboring cues with compatible audio."""
    if abs(a["index"] - b["index"]) != 1 or _conflicts(a, b):
        return 0.
    if not a.get("solo", True) or not b.get("solo", True):
        return 0.
    first, second = sorted((lines[a["index"]], lines[b["index"]]), key=lambda x: x["start"])
    gap = second["start"] - first.get("end", first["start"])
    if not -.10 <= gap <= .55:
        return 0.
    same_window = a["window"] == b["window"] and a["who"] and b["who"]
    if same_window and a["who"] != b["who"]:
        return 0.
    score = float(a["vector"] @ b["vector"])
    if same_window and score >= .20:
        return .30
    if score >= .34 and not (a["strong"] and b["strong"]):
        return .12
    return 0.


def reference_groups(samples, lines=None):
    """Use bounded complete linkage to prevent chains of marginal matches."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist, squareform

    for start in range(0, len(samples), 512):
        block = samples[start:start + 512]
        if len(block) == 1:
            yield _reference(block)
            continue
        vectors = np.stack([s["vector"] for s in block])
        female = np.array([s["female"] for s in block])[:, None]
        pitch = np.array([_pitch(s) for s in block])[:, None]
        distances = squareform(np.maximum(0., pdist(vectors, "cosine")
                                          + _pitch_penalty(pdist(pitch, "cityblock"))
                                          + .12 * pdist(female, "sqeuclidean")))
        windows = {}
        positions = {}
        for i, s in enumerate(block):
            if lines is not None:
                for index in (s["index"] - 1, s["index"] + 1):
                    if index in positions:
                        j = positions[index]
                        bonus = _continuation(s, block[j], lines)
                        distances[i, j] = distances[j, i] = max(0., distances[i, j] - bonus)
                positions[s["index"]] = i
            neighbors = windows.setdefault(s["window"], [])
            for j in neighbors:
                if _conflicts(s, block[j]):
                    distances[i, j] = distances[j, i] = 2.
            neighbors.append(i)
        tree = linkage(squareform(distances, checks=False), method="complete")
        clusters = {}
        for label, s in zip(fcluster(tree, .50, criterion="distance"), block):
            clusters.setdefault(label, []).append(s)
        for group in clusters.values():
            yield _reference(group)


def _overlap_conflict(group, other):
    by_window = {}
    for s in other["members"]:
        by_window.setdefault(s["window"], []).append(s)
    return any(_conflicts(s, t) for s in group["members"]
               for t in by_window.get(s["window"], ()))


def _combine(group, candidates, minimum):
    """Reconcile recurring voices across blocks, leaving close races separate."""
    scores = []
    for i, other in enumerate(candidates):
        score = float(group["center"] @ other["center"]
                      - .12 * (group["female"] - other["female"])**2)
        if score < minimum - .05:
            continue
        score -= float(_pitch_penalty(abs(group["pitch"] - other["pitch"])))
        # A normalized centroid alone can be misleading for a diffuse group.
        examples = group["examples"] @ other["examples"].T
        score = .75 * score + .25 * float(examples.mean())
        if (score >= minimum - .05 and np.percentile(examples, 20) >= .32
                and not _overlap_conflict(group, other)):
            scores.append((score, i))
    scores.sort(reverse=True)
    if not scores or scores[0][0] < minimum:
        return False
    if len(scores) > 1 and scores[0][0] - scores[1][0] < .05:
        group["uncertain"] = True
        return False
    target = candidates[scores[0][1]]
    target.update(_reference(target["members"] + group["members"]))
    return True


def _mutual_matches(groups):
    """Reconcile small repeated fragments only when both prefer each other."""
    recurring = [g for g in groups if len(g["clean"]) >= 2]
    if len(recurring) < 2:
        return groups
    centers = np.stack([g["center"] for g in recurring])
    raw = np.stack([g["profile_center"] for g in recurring])
    partners = {}
    for i, g in enumerate(recurring):
        scores = .5 * (centers @ g["center"] + raw @ g["profile_center"])
        scores[i] = -1.
        j = int(scores.argmax())
        score = scores[j]
        scores[j] = -1.
        if score >= .43 and score - scores.max() >= .055:
            partners[i] = j
    consumed = set()
    for i, j in partners.items():
        if j <= i or partners.get(j) != i:
            continue
        a, b = recurring[i], recurring[j]
        if all(s["strong"] for s in a["clean"] + b["clean"]):
            continue
        if abs(a["female"] - b["female"]) > .55 or abs(a["pitch"] - b["pitch"]) > .60:
            continue
        if _overlap_conflict(a, b):
            continue
        a.update(_reference(a["members"] + b["members"]))
        consumed.add(id(b))
    return [g for g in groups if id(g) not in consumed]


def _consolidate_recurring(groups):
    """Reunite fragments only when independent turns prefer the same stable speaker."""
    established = []
    for group in sorted(_mutual_matches(groups), key=lambda g: -len(g["clean"])):
        candidates = [g for g in established if len(g["clean"]) >= 5]
        if not candidates or len(group["clean"]) < 2:
            established.append(group)
            continue
        # Verify against the original encoder output, not the denoised vectors
        # used to propose clusters. Require a clear lead over competing voices.
        vectors = np.stack([s.get("profile_vector", s["vector"]) for s in group["clean"]])
        centers = np.stack([g["profile_center"] for g in candidates])
        similarities = vectors @ centers.T
        top = int(np.argmax(centers @ group["profile_center"]))
        target = candidates[top]
        other = np.max(np.delete(similarities, top, axis=1), axis=1, initial=0.)
        agreement = (similarities[:, top] >= .30) & (similarities[:, top] - other >= .10)
        if (agreement.mean() >= .80 and float(target["profile_center"] @ group["profile_center"]) >= .50
                and abs(group["female"] - target["female"]) < .65
                and not _overlap_conflict(group, target)):
            target.update(_reference(target["members"] + group["members"]))
        else:
            established.append(group)
    return established


def _join_profile(group, anchor, profile):
    """Demand more acoustic support for a much weaker match to a known voice."""
    direct = float(group["profile_center"] @ profile["embedding"])
    baseline = float(anchor["profile_center"] @ profile["embedding"])
    if abs(group["pitch"] - anchor["pitch"]) > .75:
        minimum = .58
    elif direct >= .70 and baseline >= .70:
        minimum = .36
    elif baseline - direct > .15:
        minimum = .58
    elif min(baseline, direct) >= .58:
        minimum = .42
    else:
        minimum = .50
    return _combine(group, [anchor], minimum)


def _recover_profile(group, anchors, profiles, threshold):
    """Cross-check a borderline turn against both the library and this recording."""
    candidates = []
    for profile in profiles:
        anchor = anchors.get(profile["name"])
        if anchor is None:
            continue
        direct = float(group["profile_center"] @ profile["embedding"])
        if direct < threshold - .12:
            continue
        combined = unit(group["profile_center"] + anchor["profile_center"])
        winner, _ = _profile_vote(combined, profiles, threshold)
        if winner is profile:
            candidates.append(anchor)
    minimum = .49
    if len(candidates) == 1 and len(candidates[0]["clean"]) == 1 and len(group["clean"]) == 1:
        minimum = .44
    return _combine(group, candidates, minimum)


def _candidate_scores(sample, identities, by_window, by_index, lines):
    """Compare uncertain speech with frozen references and nearby clean turns."""
    i = sample["index"]
    bonuses = {}
    for j in (i - 1, i + 1):
        if j in by_index:
            name, other = by_index[j]
            bonus = _continuation(sample, other, lines)
            bonuses[name] = max(bonuses.get(name, 0.), min(.18, bonus))
    scores = []
    for name, group in identities.items():
        if any(_conflicts(sample, t) for t in by_window.get((name, sample["window"]), ())):
            continue
        score = match_score(sample, group)
        if len(group["clean"]) >= 3:
            # A single unreliable gender prediction should not veto repeated
            # independent acoustic matches.
            score = max(score, float(sample["vector"] @ group["center"]) - .06)
        if score >= .18:
            score += bonuses.get(name, 0.)
        scores.append((score, name))
    return sorted(scores, reverse=True)


def identify_characters(samples, lines, profiles, threshold, *, dynamic):
    """Anchor saved voices first, then discover and rank the remaining cast."""
    valid = []
    for p in profiles:
        v = np.asarray(p["embedding"]).ravel()
        if (samples and v.shape == samples[0].get("profile_vector", samples[0]["vector"]).shape
                and np.isfinite(v).all() and np.linalg.norm(v) > 1e-8):
            valid.append(dict(p, embedding=unit(v)))
    saved = {p["name"]: [] for p in valid}
    remaining = []
    weak = []
    usable = []
    for s in sorted(samples, key=lambda x: x["index"]):
        if not (s["strong"] or s["eligible"]):
            weak.append(s)
            continue
        usable.append(s)
    for s in _support_recurring_turns(usable, valid, threshold):
        p, ambiguous = _profile_vote(s.get("profile_vector", s["vector"]), valid, threshold)
        if ambiguous:
            lines[s["index"]]["speaker_uncertain"] = True
        if p:
            saved[p["name"]].append(s)
        else:
            remaining.append(s)

    anchors = {}
    matched = {}
    for p in valid:
        name = p["name"]
        # A profile is a reference, never permission to join two conflicting
        # speakers. Give the best-supported clean match first claim on it.
        groups = sorted(reference_groups(saved[name], lines), key=lambda g: (
            float(g["profile_center"] @ p["embedding"]) + .04 * min(3, len(g["clean"]))
            + .05 * any(s["strong"] for s in g["clean"])), reverse=True)
        for group in groups:
            if name not in anchors:
                anchors[name] = group
                matched[name] = p
            elif not _join_profile(group, anchors[name], p):
                for s in group["members"]:
                    lines[s["index"]]["speaker_uncertain"] = True
                remaining.extend(group["members"])

    automatic = []
    groups = list(reference_groups(remaining, lines))
    for group in rank_groups(groups, lines) if groups else ():
        # Several weak individual matches may agree on one clear profile.
        p, ambiguous = _profile_vote(group["profile_center"], valid, threshold)
        if p and p["name"] not in anchors and len(group["clean"]) >= 2:
            anchors[p["name"]] = group
            matched[p["name"]] = p
            continue
        if p and p["name"] in anchors:
            if _join_profile(group, anchors[p["name"]], p):
                continue
        elif _recover_profile(group, anchors, valid, threshold):
            continue
        if not _combine(group, automatic, .44 if len(group["clean"]) == 1 else .60):
            group["uncertain"] = ambiguous or group.get("uncertain", False)
            automatic.append(group)

    # Compare newly consolidated groups again. Several separate turns may
    # jointly identify a profile even when no individual turn passed.
    recurring = []
    singles = []
    for group in _consolidate_recurring(automatic):
        if len(group["members"]) == 1:
            singles.append(group["members"][0])
            continue
        p, _ = _profile_vote(group["profile_center"], valid, threshold)
        if p and p["name"] not in anchors and len(group["clean"]) >= 2:
            anchors[p["name"]] = group
            matched[p["name"]] = p
        elif p and p["name"] in anchors and _join_profile(group, anchors[p["name"]], p):
            continue
        else:
            if len(group["members"]) == 2:
                a, b = group["members"]
                if (max(a["seconds"], b["seconds"]) < 1. and not _continuation(a, b, lines)
                        and float(a["vector"] @ b["vector"]) < .58):
                    # Two fleeting, marginally similar sounds are insufficient
                    # to create a speaker. Check each against the stable cast.
                    singles.extend((a, b))
                    continue
            recurring.append(group)

    reserved = {p["name"].casefold() for p in profiles}
    review = "Review"
    while review.casefold() in reserved:
        review += " (uncertain)"
    number = 0
    identities = dict(anchors)
    for group in rank_groups(recurring, lines) if recurring else ():
        number += 1
        while f"speaker_{number:02d}" in reserved:
            number += 1
        identities[f"Speaker_{number:02d}"] = group
    window_members = {}
    by_index = {}
    for i, (name, group) in enumerate(identities.items(), 1):
        group["id"] = f"Identity_{i:03d}"
        clean = {s["index"] for s in group["clean"]}
        has_strong = any(s["strong"] for s in group["clean"])
        for s in group["members"]:
            window_members.setdefault((name, s["window"]), []).append(s)
            by_index[s["index"]] = (name, s)
            line = lines[s["index"]]
            reference = (s["index"] in clean and (s["strong"] or (not has_strong and len(clean) >= 2))
                         and not line.get("speaker_uncertain"))
            line.update(speaker=name, detected_identity=group["id"], voice_reference=reference,
                        speaker_uncertain=bool(line.get("speaker_uncertain") or not reference
                                               or (name not in matched and len(clean) == 1)
                                               or group.get("uncertain")))

    # A short turn alone cannot establish a new character. A direct, clear
    # voiceprint match can still recover an otherwise unused saved profile.
    tentative_profiles = {}
    for s in sorted(singles + weak, key=lambda x: (not x["strong"], x["index"])):
        scores = _candidate_scores(s, identities, window_members, by_index, lines)
        line = lines[s["index"]]
        rejected = line.get("speaker_uncertain", False)
        line["speaker_uncertain"] = True
        confident = ambiguous = False
        if scores:
            name = scores[0][1]
            g = identities[name]
            margin = scores[0][0] - scores[1][0] if len(scores) > 1 else 1.
            minimum = .33 if len(g["clean"]) >= 3 else .40
            confident = scores[0][0] >= minimum and margin >= .07
            ambiguous = scores[0][0] >= .30 and margin < .07
            if rejected and name in matched:
                confident = confident and scores[0][0] >= .62
        direct, _ = _profile_vote(s.get("profile_vector", s["vector"]), valid, threshold + .10)
        if (direct and direct["name"] not in anchors and s.get("solo", True) and s["seconds"] >= .30
                and not rejected and (not confident or scores[0][0] < threshold)
                and not any(_conflicts(s, t) for t in window_members.get((direct["name"], s["window"]), ()))):
            name = direct["name"]
            matched[name] = direct
            if name not in tentative_profiles:
                tentative_profiles[name] = f"Identity_{len(identities) + len(tentative_profiles) + 1:03d}"
            line.update(speaker=name, detected_identity=tentative_profiles[name])
        elif confident:
            line.update(speaker=name, detected_identity=g["id"])
        elif s["strong"] and not ambiguous:
            number += 1
            while f"speaker_{number:02d}" in reserved:
                number += 1
            name = f"Speaker_{number:02d}"
            group = _reference([s])
            group["id"] = f"Identity_{len(identities) + len(tentative_profiles) + 1:03d}"
            identities[name] = group
            by_index[s["index"]] = (name, s)
            line.update(speaker=name, detected_identity=group["id"], voice_reference=not rejected)
        elif dynamic:
            line["speaker"] = review
        else:
            # A tentative fixed-mode voice is not a detected identity. Never
            # assign a weak match to a saved profile by default.
            line["speaker"] = next((name for _, name in scores if name not in matched), None)
        if line.get("detected_identity"):
            window_members.setdefault((line["speaker"], s["window"]), []).append(s)
    for name, identity in tentative_profiles.items():
        identities[name] = dict(id=identity)
    if dynamic:
        for line in lines:
            if not line.get("speaker"):
                line.update(speaker=review, speaker_uncertain=True)
    return matched, identities
