"""Unit tests for reassigning absorbed speakers to the preceding speaker/voice."""
import unittest

from modules.diarization import (
    absorb_speakers_into_previous,
    assign_subtitles_to_speaker,
    merge_continuous_subtitles,
    rename_speaker,
)
from modules.audio_utils import resolve_voice_for_subtitle
from modules.subtitles import has_saved_cast, sync_subtitles_with_disk


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in globals().items()
                              if name.startswith("test_"))


def test_absorb_mid_timeline_and_leading_lines():
    subtitles = [
        {"id": 1, "start": 0.0, "end": 1.0, "speaker": "Speaker_X", "assigned_voice": "⚡ Supertonic [M3]", "text": "Lead"},
        {"id": 2, "start": 2.0, "end": 4.0, "speaker": "Speaker_A", "assigned_voice": "⚡ Supertonic [M5]", "text": "A1", "voice_override": True, "detected_identity": "Identity_001"},
        {"id": 3, "start": 5.0, "end": 6.5, "speaker": "Speaker_X", "assigned_voice": "⚡ Supertonic [M3]", "text": "X2", "speaker_uncertain": True},
        {"id": 4, "start": 7.0, "end": 8.0, "speaker": "Speaker_X", "assigned_voice": "⚡ Supertonic [M3]", "text": "X3"},
        {"id": 5, "start": 9.0, "end": 11.0, "speaker": "Speaker_B", "assigned_voice": "⚡ Supertonic [F4]", "text": "B1", "detected_identity": "Identity_002"},
        {"id": 6, "start": 12.0, "end": 13.0, "speaker": "Speaker_X", "assigned_voice": "⚡ Supertonic [M3]", "text": "X4", "voice_override": True},
    ]
    speakers = {
        "Speaker_A": {"gender": "male", "supertonic_voice": "M5", "segments": [], "total_duration": 0.0},
        "Speaker_B": {"gender": "female", "supertonic_voice": "F4", "is_profile": True, "segments": [], "total_duration": 0.0},
        "Speaker_X": {"gender": "male", "supertonic_voice": "M3", "segments": [], "total_duration": 0.0},
    }

    reassigned, fallback_next, target_counts = absorb_speakers_into_previous(subtitles, speakers, ["Speaker_X"])

    assert reassigned == 4
    assert fallback_next == 1
    assert target_counts == {"Speaker_A": 3, "Speaker_B": 1}
    assert "Speaker_X" not in speakers
    assert speakers["Speaker_A"]["gender"] == "male"
    assert speakers["Speaker_B"]["is_profile"] is True

    # Leading line falls back to first remaining speaker (Speaker_A)
    assert subtitles[0]["speaker"] == "Speaker_A"
    assert subtitles[0]["assigned_voice"] == "⚡ Supertonic [M5]"
    assert subtitles[0]["voice_override"] is True
    assert subtitles[0]["detected_identity"] == "Identity_001"
    assert subtitles[0]["speaker_uncertain"] is False

    # Consecutive mid-timeline lines inherit Speaker_A
    assert subtitles[2]["speaker"] == "Speaker_A"
    assert subtitles[3]["speaker"] == "Speaker_A"
    assert subtitles[2]["speaker_uncertain"] is False

    # Last line inherits Speaker_B (without stale voice_override from Speaker_X)
    assert subtitles[5]["speaker"] == "Speaker_B"
    assert subtitles[5]["assigned_voice"] == "⚡ Supertonic [F4]"
    assert "voice_override" not in subtitles[5]
    assert subtitles[5]["detected_identity"] == "Identity_002"

    assert len(speakers["Speaker_A"]["segments"]) == 4
    assert len(speakers["Speaker_B"]["segments"]) == 2
    assert abs(speakers["Speaker_A"]["total_duration"] - 5.5) < 1e-6
    assert abs(speakers["Speaker_B"]["total_duration"] - 3.0) < 1e-6


def test_absorb_multiple_speakers_at_once():
    subtitles = [
        {"id": 1, "start": 0.0, "end": 1.0, "speaker": "Main", "assigned_voice": "⚡ Supertonic [M1]"},
        {"id": 2, "start": 2.0, "end": 3.0, "speaker": "Noise1", "assigned_voice": "⚡ Supertonic [M2]"},
        {"id": 3, "start": 4.0, "end": 5.0, "speaker": "Noise2", "assigned_voice": "⚡ Supertonic [F1]"},
    ]
    speakers = {
        "Main": {"supertonic_voice": "M1"},
        "Noise1": {"supertonic_voice": "M2"},
        "Noise2": {"supertonic_voice": "F1"},
    }

    reassigned, fallback_next, target_counts = absorb_speakers_into_previous(
        subtitles, speakers, ["Noise1", "Noise2"]
    )
    assert reassigned == 2
    assert fallback_next == 0
    assert target_counts == {"Main": 2}
    assert list(speakers.keys()) == ["Main"]
    assert all(s["speaker"] == "Main" and s["assigned_voice"] == "⚡ Supertonic [M1]" for s in subtitles)


def test_absorb_validation_errors():
    with unittest.TestCase().assertRaises(ValueError):
        absorb_speakers_into_previous([], {}, [])

    subtitles = [{"id": 1, "start": 0.0, "end": 1.0, "speaker": "Only"}]
    speakers = {"Only": {"supertonic_voice": "M1"}}
    with unittest.TestCase().assertRaises(ValueError):
        absorb_speakers_into_previous(subtitles, speakers, ["Only"])


def test_assign_subtitles_to_speaker():
    subtitles = [
        {"id": 1, "start": 0.0, "end": 2.0, "speaker": "Speaker_A", "assigned_voice": "⚡ Supertonic [M5]", "detected_identity": "Identity_001", "text": "A"},
        {"id": 2, "start": 2.5, "end": 4.0, "speaker": "Speaker_B", "assigned_voice": "⚡ Supertonic [F2]", "voice_override": True, "speaker_uncertain": True, "detected_identity": "Identity_002", "text": "B"},
        {"id": 3, "start": 5.0, "end": 6.0, "speaker": "Speaker_B", "assigned_voice": "⚡ Supertonic [F2]", "text": "B2"},
    ]
    speakers = {
        "Speaker_A": {"gender": "male", "supertonic_voice": "M5", "assigned_voice": "⚡ Supertonic [M5]", "segments": [], "total_duration": 0.0},
        "Speaker_B": {"gender": "female", "supertonic_voice": "F2", "assigned_voice": "⚡ Supertonic [F2]", "segments": [], "total_duration": 0.0},
    }

    moved = assign_subtitles_to_speaker(subtitles, speakers, ["2"], "Speaker_A")
    assert moved == 1
    assert subtitles[1]["speaker"] == "Speaker_A"
    assert subtitles[1]["assigned_voice"] == "⚡ Supertonic [M5]"
    assert subtitles[1]["detected_identity"] == "Identity_001"
    assert subtitles[1]["speaker_uncertain"] is False
    assert "voice_override" not in subtitles[1]
    assert len(speakers["Speaker_A"]["segments"]) == 2
    assert len(speakers["Speaker_B"]["segments"]) == 1
    assert abs(speakers["Speaker_A"]["total_duration"] - 3.5) < 1e-6
    assert abs(speakers["Speaker_B"]["total_duration"] - 1.0) < 1e-6
    assert speakers["Speaker_A"]["gender"] == "male"

    with unittest.TestCase().assertRaises(ValueError):
        assign_subtitles_to_speaker(subtitles, speakers, ["1"], "Missing")
    with unittest.TestCase().assertRaises(ValueError):
        assign_subtitles_to_speaker(subtitles, speakers, [], "Speaker_A")


def test_rename_speaker_preserves_metadata_and_downstream_compatibility():
    subtitles = [
        {"id": 1, "start": 0.0, "end": 1.5, "speaker": "Speaker_01", "assigned_voice": "⚡ Supertonic [M5]", "detected_identity": "Identity_001", "text": "Hello"},
        {"id": 2, "start": 1.6, "end": 3.0, "speaker": "Speaker_01", "assigned_voice": "⚡ Supertonic [M5]", "detected_identity": "Identity_001", "text": "world"},
        {"id": 3, "start": 4.0, "end": 5.0, "speaker": "Speaker_02", "assigned_voice": "⚡ Supertonic [F4]", "text": "Hi"},
    ]
    speakers = {
        "Speaker_01": {
            "gender": "male",
            "is_female": False,
            "avg_f0": 118.0,
            "supertonic_voice": "M5",
            "assigned_voice": "⚡ Supertonic [M5]",
            "preview_file": "Speaker_01_clean_voice.wav",
            "voice_path": "Speaker_01_clean_voice.wav",
            "is_profile": True,
            "segments": [],
            "total_duration": 0.0,
        },
        "Speaker_02": {
            "gender": "female",
            "supertonic_voice": "F4",
            "assigned_voice": "⚡ Supertonic [F4]",
            "segments": [],
            "total_duration": 0.0,
        },
    }

    assert rename_speaker(subtitles, speakers, "Speaker_01", "Speaker_01") == 0

    for bad_name in ("", "   ", "Bad/Name", "Bad[Name]", "Bad|Name", "?Lead", "a..b", "speaker_02"):
        with unittest.TestCase().assertRaises(ValueError):
            rename_speaker(subtitles, speakers, "Speaker_01", bad_name)

    updated = rename_speaker(subtitles, speakers, "Speaker_01", "Arthas")
    assert updated == 2
    assert "Speaker_01" not in speakers
    assert "Arthas" in speakers
    info = speakers["Arthas"]
    assert info["preview_file"] == "Speaker_01_clean_voice.wav"
    assert info["voice_path"] == "Speaker_01_clean_voice.wav"
    assert info["is_profile"] is True
    assert info["gender"] == "male"
    assert info["avg_f0"] == 118.0
    assert len(info["segments"]) == 2
    assert abs(info["total_duration"] - 2.9) < 1e-6
    assert info["segments"][0] is subtitles[0]
    assert all(s["speaker"] == "Arthas" for s in subtitles[:2])

    project = {"speakers": speakers, "subtitles": subtitles}
    assert has_saved_cast(project) is True

    engine, voice, ref = resolve_voice_for_subtitle(
        subtitles[0]["assigned_voice"], subtitles[0]["speaker"], {"data": project}
    )
    assert (engine, voice, ref) == ("supertonic", "M5", None)

    synced = sync_subtitles_with_disk(
        subtitles,
        [{"id": 1, "start": 0.0, "end": 1.5, "text": "Ahoj"},
         {"id": 2, "start": 1.6, "end": 3.0, "text": "svet"},
         {"id": 3, "start": 4.0, "end": 5.0, "text": "Čau"}],
        speakers,
    )
    assert [s["speaker"] for s in synced] == ["Arthas", "Arthas", "Speaker_02"]
    assert [s["assigned_voice"] for s in synced] == ["⚡ Supertonic [M5]", "⚡ Supertonic [M5]", "⚡ Supertonic [F4]"]

    merged = merge_continuous_subtitles(subtitles[:2], max_gap=0.40, speakers=speakers)
    assert len(merged) == 1
    assert merged[0]["speaker"] == "Arthas"
