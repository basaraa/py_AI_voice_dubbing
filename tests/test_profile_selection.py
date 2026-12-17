"""Offline tests for profile filtering, project reuse and voice resolution."""
import json
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in globals().items()
                              if name.startswith("test_"))


def test_only_selected_enabled_profiles_get_encoded():
    with patch.dict(os.environ, DUBBING_AI_WORKER="1"):
        import modules.diarization as d
    meta = {"A": {"voice": "A voice"}, "B": {"voice": "B voice"},
            "C": {"voice": "C voice", "enabled": False}}
    with (patch.object(d, "load_speaker_profiles_meta", return_value=meta),
          patch.object(d.os.path, "exists", return_value=True),
          patch.object(d, "get_or_compute_profile_embedding", return_value=np.array([1., 0.])) as encode):
        selected = d.load_active_speaker_profiles(Mock(), profile_names=["B", "C"])
        assert [p["name"] for p in selected] == ["B"]
        assert selected[0]["voice"] == "B voice"
        assert d.load_active_speaker_profiles(Mock(), profile_names=[]) == []
        assert encode.call_count == 1
        assert [p["name"] for p in d.load_active_speaker_profiles(Mock())] == ["A", "B"]


def test_dynamic_profile_voice_survives_synthesis_and_sync():
    with patch.dict(os.environ, DUBBING_AI_WORKER="1"):
        import modules.diarization as d
        from modules.audio_utils import resolve_voice_for_subtitle
        from modules.subtitles import sync_subtitles_with_disk
    samples = [dict(index=i, clip=np.ones(32000), seconds=2., strong=True, eligible=True,
                    window=i, who=1, conflicts=set()) for i in range(3)]
    cues = [dict(id=i+1, start=2.*i, end=2.*i+2, text=str(i), voice_override=True)
            for i in range(4)]
    encoder = Mock(backend="test")
    encoder.embed_utterance.side_effect = np.eye(3)
    voice = "⚡ Supertonic [M5]"
    profiles = [dict(name="Known", embedding=np.eye(3)[0], voice=voice),
                dict(name="Excluded", embedding=np.eye(3)[1], voice="⚡ Supertonic [M4]")]
    def dialogue_samples(audio, lines, *args):
        for line in lines[:3]:
            line["speech_seconds"] = 2.
        return samples

    with (patch.object(d, "load_silero_vad_model"), patch.object(d, "dialogue_samples", dialogue_samples),
          patch.object(d, "classify_segments_gender_neural_batched", return_value=[("male", .1)] * 3),
          patch.object(d, "OfflineSpeakerEncoder", return_value=encoder), patch.object(d, "clear_vram"),
          patch.object(d, "estimate_pitch_f0", return_value=110.), patch.object(d, "scan_voices_directory")):
        lines, speakers = d.diarize_segments_direct("unused", cues, max_speakers=None, log_cb=Mock(),
                                                   active_profiles=profiles, profile_names=["Known"])
    assert lines[0]["speaker"] == "Known" and lines[0]["assigned_voice"] == voice
    assert "Excluded" not in speakers and lines[1]["speaker"] != lines[2]["speaker"]
    assert all(line["assigned_voice"] != voice for line in lines[1:])
    assert lines[3]["speaker_uncertain"] and not lines[3]["voice_reference"]
    state = json.loads(json.dumps({"data": {"speakers": speakers}}))
    synced = sync_subtitles_with_disk(lines, [dict(start=s["start"], end=s["end"], text=s["text"])
                                              for s in lines], speakers)
    assert synced[3]["speaker_uncertain"]
    assert resolve_voice_for_subtitle(voice, "Known", state, default_engine="higgs") == ("supertonic", "M5", None)
    assert resolve_voice_for_subtitle("Supertonic [F4]", "Known", state, voice_override=True)[1] == "F4"
    saved = state["data"]["speakers"]["Known"]
    saved["assigned_voice"] = "🧬 [Klon] Ada"
    assert resolve_voice_for_subtitle("", "Known", state, voices={"Ad": "wrong", "Ada": "correct"})[2] == "correct"
    saved["assigned_voice"] = "🎙️ [Edge] en-US - Christopher (Male)"
    assert resolve_voice_for_subtitle("", "Known", state)[1] == "en-US-ChristopherNeural"
    same = [dict(line, assigned_voice=voice) for line in lines[:2]]
    assert len(d.merge_continuous_subtitles(same)) == 2
    same[1]["speaker"] = same[0]["speaker"]
    assert len(d.merge_continuous_subtitles(same)) == 2
    same[1]["detected_identity"] = same[0]["detected_identity"]
    assert len(d.merge_continuous_subtitles(same)) == 1


def test_fixed_mode_preview_excludes_longer_overflow_even_without_strong_references():
    import tempfile
    from pathlib import Path
    import soundfile as sf
    with patch.dict(os.environ, DUBBING_AI_WORKER="1"):
        import modules.diarization as d
    lines = [dict(start=0., end=1., voice_reference=False),
             dict(start=1., end=4., voice_reference=False, shared_voice=True)]
    speakers = {"Speaker_01": dict(segments=lines)}
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
        audio = Path(folder) / "sample.wav"
        sf.write(audio, np.repeat([.25, -.25], [16000, 48000]), 16000)
        d.generate_speaker_previews(audio, speakers, folder)
        preview, _ = sf.read(speakers["Speaker_01"]["preview_file"])
        assert len(preview) and np.all(preview > 0)


def test_cache_honors_dynamic_mode_selection_and_profile_changes():
    with patch.dict(os.environ, DUBBING_AI_WORKER="1"):
        from modules.subtitles import matches_diarization_settings
    fixed = dict(max_speakers=6, profile_names=None)
    dynamic = dict(max_speakers=None, profile_names=["A"], profiles={"A": ["M1", "A.wav", 123]})
    project = json.loads(json.dumps(dict(diarization_settings=dynamic)))
    assert matches_diarization_settings({}, fixed)
    assert not matches_diarization_settings({}, dynamic)
    assert not matches_diarization_settings(project, fixed)
    assert matches_diarization_settings(project, dynamic)
    assert not matches_diarization_settings(project, dict(dynamic, profile_names=["B"]))
    assert not matches_diarization_settings(project, dict(dynamic, profiles={"A": ["M2", "A.wav", 123]}))
