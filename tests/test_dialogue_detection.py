"""Offline regression tests without downloads, model weights or GUI initialization."""
import io
import json
import re
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from modules import dialogue_detection as dd


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in globals().items()
                              if name.startswith("test_"))


def sample(i, vector, female=.1, strong=True, who=1, window=0, conflicts=()):
    return dict(index=i, vector=dd.unit(np.array(vector, dtype=float)), female=female,
                seconds=2. if strong else .8, strong=strong, eligible=True,
                window=window, who=who, conflicts=set(conflicts))


def cues(n):
    return [dict(start=i*2., end=i*2.+2, text="Existing translated subtitle",
                 speaker=None, voice_reference=False) for i in range(n)]


def test_pyannote_downloads_only_once_on_cache_miss():
    from huggingface_hub.errors import LocalEntryNotFoundError
    log = Mock()
    with (patch.object(dd, "local_onnx", side_effect=[LocalEntryNotFoundError("missing"), "cached"]),
          patch("huggingface_hub.hf_hub_download", return_value="cached") as download):
        assert dd.pyannote_path(log) == "cached"
        assert dd.pyannote_path(log) == "cached"
        download.assert_called_once_with(dd.PYANNOTE_REPO, "onnx/model.onnx", token=False)
        log.assert_called_once()


def test_pyannote_local_error_does_not_trigger_download():
    with (patch.object(dd, "local_onnx", side_effect=PermissionError("blocked")),
          patch("huggingface_hub.hf_hub_download") as download):
        with unittest.TestCase().assertRaises(PermissionError):
            dd.pyannote_path(print)
        download.assert_not_called()


def test_whisper_small_download_then_offline_reuse():
    from huggingface_hub.errors import LocalEntryNotFoundError
    with (patch("huggingface_hub.snapshot_download",
                side_effect=[LocalEntryNotFoundError("missing"), "cached", "cached"]) as fetch,
          patch.object(dd.Path, "is_file", return_value=True)):
        assert dd.whisper_path("small", Mock()) == "cached"
        assert dd.whisper_path("small", Mock()) == "cached"
        assert [c.kwargs.get("local_files_only", False) for c in fetch.call_args_list] == [True, False, True]
        assert fetch.call_args_list[1].args == ("Systran/faster-whisper-small",)


def test_partial_whisper_small_and_offline_medium_fallback():
    with (patch("huggingface_hub.snapshot_download",
                side_effect=["partial", OSError("offline"), "medium"]) as fetch,
          patch.object(dd.Path, "is_file", side_effect=[False, True, True, True, True]),
          patch.object(dd, "pyannote_path", side_effect=OSError("offline")),
          patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=Mock(return_value="loaded")),
                                   "onnxruntime": Mock()})):
        _, verifier = dd.load_detectors(Mock())
        assert verifier["model"] == "loaded" and verifier["size"] == "medium"
        fetch.assert_called_with("Systran/faster-whisper-medium", local_files_only=True, token=False)


def test_whisper_prefers_cuda_and_recovers_on_first_inference():
    ct = Mock()
    ct.get_cuda_device_count.return_value = 1
    ct.get_supported_compute_types.return_value = {"float16"}
    gpu, cpu = Mock(), Mock()
    gpu.transcribe.side_effect = RuntimeError("CUDA failure")
    cpu.transcribe.return_value = ([], None)
    factory = Mock(side_effect=[gpu, cpu])
    audio = np.zeros(16000, dtype="float32")
    with patch.dict(sys.modules, {"ctranslate2": ct, "faster_whisper": SimpleNamespace(WhisperModel=factory)}):
        verifier = dd.preferred_verifier("cached", "small", Mock())
        assert verifier["device"] == "cuda"
        assert dd.recognize_words(verifier, audio, Mock()) == []
        assert dd.recognize_words(verifier, audio, Mock()) == []
        assert gpu.transcribe.call_count == 1 and cpu.transcribe.call_count == 2
        assert cpu.transcribe.call_args_list[0].args[0] is audio
        assert [c.kwargs["compute_type"] for c in factory.call_args_list] == ["float16", "int8"]


def test_whisper_without_cuda_uses_cpu():
    ct = Mock()
    ct.get_cuda_device_count.return_value = 0
    with patch.dict(sys.modules, {"ctranslate2": ct, "faster_whisper": SimpleNamespace(WhisperModel=Mock())}):
        assert dd.preferred_verifier("cached", "small", Mock())["device"] == "cpu"


def test_overlap_never_trains_and_short_neighbor_not_joined():
    labels = np.repeat([1, 4, 2, 0], 25)
    turns = dd.clean_turns(labels, 0., 7.5)
    assert turns == [(0., 2.5, 1), (5., 7.5, 2)]
    words = [(.5, .7, .8), (3., 4.9, .99), (5.1, 6.7, .9)]
    _, who, spans, count, _ = dd.select_turn(turns, words)
    assert who == 2 and count == 1 and spans[0][0] >= 5
    assert dd.select_turn(turns, []) is None
    assert not dd.spoken_text("[SCREAMS] (laughing) ...")
    assert not dd.spoken_text("Aaaaaah!")
    assert dd.spoken_text("行こう！")


def test_solo_turn_selection_with_overlap_and_uncertain_words():
    model = Mock()
    model.get_inputs.return_value = [SimpleNamespace(name="audio", shape=[1, 1, 160000])]
    labels = np.repeat([1, 4, 2, 0], 25)
    model.run.return_value = [np.eye(7)[labels][None]]
    audio = np.zeros(160000, dtype="float32")
    assert np.array_equal(dd.speaker_frames(model, audio), labels)
    assert model.run.call_args.args[1]["audio"].shape == (1, 1, 160000)
    whisper = Mock()
    words = [SimpleNamespace(start=i, end=i+.5, word=text, probability=p)
             for i, (text, p) in enumerate([("Aaaaa", .99), ("Go", .9), ("noise", .1)])]
    whisper.transcribe.return_value = ([SimpleNamespace(no_speech_prob=.05, words=words)], None)
    assert dd.transcribe_words(whisper, audio) == [(1, 1.5, .9)]


def test_vad_rejection_cannot_create_identity():
    audio = io.BytesIO()
    sf.write(audio, np.ones(32000, dtype="float32") * .25, 16000, format="WAV")
    audio.seek(0)
    with patch.object(dd, "load_detectors", return_value=(None, None)):
        samples = dd.dialogue_samples(audio, cues(1), object(), lambda x,*a,**k: (x,16000,0.),
                                      lambda x, sr: x, print)
    assert samples == []


def test_same_gender_conflicts_and_local_numbers():
    a = sample(0, [1, 0], conflicts=[(1, 2)])
    b = sample(1, [1, .05], who=2, conflicts=[(1, 2)])
    assert len(dd.cluster_references([a, b])) == 2
    b["window"] = 10
    assert len(dd.cluster_references([a, b])) == 1


def test_short_answers_and_frozen_gender():
    lines = cues(4)
    samples = [sample(0, [1, 0]), sample(1, [0, 1], strong=False),
               sample(2, [.05, 1], strong=False), sample(3, [1, .02], .99, False)]
    dd.identify(samples, lines, 6, [], .5, print)
    assert lines[1]["speaker"] == lines[2]["speaker"] != lines[0]["speaker"]
    assert lines[3]["speaker"] == lines[0]["speaker"]
    assert not lines[3]["voice_reference"]


def test_overflow_never_contaminates_main_speakers():
    lines = cues(8)
    samples = [sample(i, v) for i, v in enumerate(np.eye(8))]
    dd.identify(samples, lines, 6, [], .5, print)
    assert len({line["speaker"] for line in lines}) == 6
    assert len({line["detected_identity"] for line in lines}) == 8
    assert sum(line["voice_reference"] for line in lines) == 6


def test_offline_subtitle_pipeline():
    # Exercise the actual entry point with deterministic inference and real WAV decoding.
    config = SimpleNamespace(SAMPLE_RATE=24000, np=np, re=re, DEVICE="cpu",
                             SUPERTONIC_MALE_RANKED=["M5"], SUPERTONIC_FEMALE_RANKED=["F4"])
    utils = Mock()
    utils.__all__ = []
    utils.estimate_pitch_f0.return_value = 120.
    utils.scan_voices_directory.return_value = {}
    with patch.dict(sys.modules, {"modules.config": config, "modules.audio_utils": utils}):
        from modules import diarization as d

    lines = cues(5)
    original = [dict(line) for line in lines]
    audio = io.BytesIO()
    sf.write(audio, np.ones(160000, dtype="float32") * .1, 16000, format="WAV")
    audio.seek(0)
    words = [(start+j*.6, start+(j+1)*.6, .95) for start in [0., 2., 4.]
             for j in range(3)] + [(6., 6.4, .9)]
    encoder = Mock(backend="test")
    encoder.embed_utterance.side_effect = [np.array(x) for x in [[1,0],[0,1],[1,0],[1,0]]]
    profiles = [dict(name="Saved", voice="Supertonic [F2]", embedding=np.array([0., 1.]))]
    with (patch.object(dd, "load_detectors", return_value=(None, object())),
          patch.object(dd, "recognize_words", return_value=words),
          patch.object(d, "OfflineSpeakerEncoder", return_value=encoder),
          patch.object(d, "load_silero_vad_model", return_value=object()),
          patch.object(d, "extract_speech_with_vad", side_effect=lambda x,*a,**k: (x,16000,1.)),
          patch.object(d, "classify_segments_gender_neural_batched",
                       return_value=[("male",.1),("female",.95),("male",.05),("female",.99)])):
        result, speakers = d.diarize_segments_direct(audio, lines, active_profiles=profiles)
    assert len(speakers) == 2
    assert result[1]["assigned_voice"] == "Supertonic [F2]"
    assert result[3]["speaker"] == result[0]["speaker"]
    assert speakers[result[0]["speaker"]]["gender"] == "male"
    assert result[4]["speaker_uncertain"] and not result[4]["voice_reference"]
    assert all((a["start"],a["end"],a["text"]) == (b["start"],b["end"],b["text"])
               for a,b in zip(result, original))
    json.dumps([result, speakers])
