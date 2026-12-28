"""Verify chunked HTDemucs, streamed DeepFilterNet3, center RMS, and detector cleanup."""
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from modules import audio_utils, dialogue_detection


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in globals().items()
                              if name.startswith("test_"))


def test_plan_audio_chunks_merges_tiny_tail():
    assert audio_utils._plan_audio_chunks(0, 24000, 5.0, 0.5) == []
    assert audio_utils._plan_audio_chunks(48000, 24000, 10.0, 0.5) == [(0, 48000)]
    chunks = audio_utils._plan_audio_chunks(int(24000 * 10.5), 24000, 5.0, 0.5)
    assert chunks == [(0, 120000), (120000, 252000)]
    exact = audio_utils._plan_audio_chunks(24000 * 10, 24000, 5.0, 0.5)
    assert exact == [(0, 120000), (120000, 240000)]


def test_separate_sources_chunked_exact_length_continuity_and_cleanup():
    import torch

    class _FakeSeparator:
        samplerate = 44100
        audio_channels = 2

        def __init__(self):
            self.calls = 0

        def separate_tensor(self, wav, sr):
            self.calls += 1
            assert sr == 44100
            assert wav.shape[0] == 2
            # Return fixed gain stems without per-chunk rescaling
            vocals = wav * 0.6
            drums = wav * 0.1
            bass = wav * 0.15
            other = wav * 0.15
            return wav, {"vocals": vocals, "drums": drums, "bass": bass, "other": other}

    with tempfile.TemporaryDirectory() as folder:
        in_sr = 24000
        total_frames = int(in_sr * 4.5)
        t = np.arange(total_frames, dtype=np.float32) / in_sr
        # Varying amplitude across chunks to catch any per-chunk rescale bug
        env = np.where(t < 2.0, 0.05, 0.5).astype(np.float32)
        wave = env * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        in_wav = Path(folder) / "extracted_audio.wav"
        sf.write(str(in_wav), wave, in_sr, subtype="PCM_16")

        out_dir = Path(folder) / "separation"
        stale = out_dir / "htdemucs" / "extracted_audio"
        stale.mkdir(parents=True)

        fake_sep = _FakeSeparator()
        voc_path, bgm_path = audio_utils.separate_sources_chunked(
            str(in_wav),
            str(out_dir),
            log_cb=lambda _: None,
            chunk_seconds=1.5,
            overlap_seconds=0.3,
            context_seconds=0.25,
            separator=fake_sep,
        )

        expected_frames = int(round(total_frames * 44100 / in_sr))
        assert fake_sep.calls == 3
        assert not (out_dir / "htdemucs").exists()
        assert not (out_dir / "vocals.wav.tmp").exists()
        assert not (out_dir / "bgm.wav.tmp").exists()

        voc, v_sr = sf.read(voc_path, always_2d=True)
        bgm, b_sr = sf.read(bgm_path, always_2d=True)
        assert v_sr == 44100 and b_sr == 44100
        assert voc.shape == (expected_frames, 2)
        assert bgm.shape == (expected_frames, 2)
        # Check amplitude ratio holds in both quiet and loud halves (no per-chunk rescale)
        quiet_v = np.max(np.abs(voc[:44100]))
        loud_v = np.max(np.abs(voc[-44100:]))
        np.testing.assert_allclose(loud_v / quiet_v, 10.0, rtol=0.05)
        np.testing.assert_allclose(voc, bgm * 1.5, atol=2e-3)


def test_separate_sources_chunked_removes_tmp_on_error():
    class _FailingSeparator:
        samplerate = 44100
        audio_channels = 2

        def separate_tensor(self, wav, sr):
            raise RuntimeError("boom")

    with tempfile.TemporaryDirectory() as folder:
        in_wav = Path(folder) / "audio.wav"
        sf.write(str(in_wav), np.zeros(24000, dtype=np.float32), 24000)
        out_dir = Path(folder) / "sep"
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "boom"):
            audio_utils.separate_sources_chunked(
                str(in_wav),
                str(out_dir),
                log_cb=lambda _: None,
                separator=_FailingSeparator(),
            )
        assert not (out_dir / "vocals.wav.tmp").exists()
        assert not (out_dir / "bgm.wav.tmp").exists()
        assert not (out_dir / "vocals.wav").exists()


def test_enhance_speech_deepfilternet_streams_without_length_drift():
    class _FakeDfState:
        def sr(self):
            return 48000

    fake_df = types.ModuleType("df")
    fake_df_enhance = types.ModuleType("df.enhance")
    fake_df_enhance.init_df = lambda: (object(), _FakeDfState(), None)
    fake_df_enhance.enhance = lambda model, state, tensor: tensor

    with tempfile.TemporaryDirectory() as folder:
        in_sr = 24000
        total_frames = int(in_sr * 4.5)
        t = np.arange(total_frames, dtype=np.float32) / in_sr
        wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        in_wav = Path(folder) / "in.wav"
        out_wav = Path(folder) / "out.wav"
        sf.write(str(in_wav), wave, in_sr, subtype="PCM_16")

        orig_plan = audio_utils._plan_audio_chunks
        with (
            patch.dict(sys.modules, {"df": fake_df, "df.enhance": fake_df_enhance}),
            patch.object(
                audio_utils,
                "_plan_audio_chunks",
                lambda total, sr, chunk_seconds, overlap_seconds=0.0: orig_plan(total, sr, 1.5, overlap_seconds),
            ),
        ):
            result = audio_utils.enhance_speech_deepfilternet(str(in_wav), str(out_wav), log_cb=lambda _: None)

        assert result == str(out_wav)
        assert not Path(str(out_wav) + ".tmp").exists()
        out, out_sr = sf.read(str(out_wav))
        assert out_sr == in_sr
        assert len(out) == total_frames
        # Check seam around 1.5s and 3.0s stays phase-accurate with overlap trimming
        np.testing.assert_allclose(out[35000:37000], wave[35000:37000], atol=1e-2)
        np.testing.assert_allclose(out[71000:73000], wave[71000:73000], atol=1e-2)


def test_extract_center_channel_streamed_rms():
    with tempfile.TemporaryDirectory() as folder:
        center_wav = Path(folder) / "center.wav"
        sf.write(str(center_wav), np.zeros(48000, dtype=np.float32), 24000)
        tracks = [{"index": 0, "channels": 6, "channel_layout": "5.1"}]
        with (
            patch.object(audio_utils, "get_video_audio_tracks", return_value=tracks),
            patch.object(audio_utils, "run_cmd"),
        ):
            assert audio_utils.extract_center_channel_for_diarization(
                str(center_wav), str(center_wav), log_cb=lambda _: None
            ) is None
            assert not center_wav.exists()

        sf.write(str(center_wav), np.full(48000, 0.2, dtype=np.float32), 24000)
        with (
            patch.object(audio_utils, "get_video_audio_tracks", return_value=tracks),
            patch.object(audio_utils, "run_cmd"),
        ):
            assert audio_utils.extract_center_channel_for_diarization(
                str(center_wav), str(center_wav), log_cb=lambda _: None
            ) == str(center_wav)


def test_dialogue_samples_clears_vram_on_exit():
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "s.wav"
        sf.write(str(wav), np.zeros(16000, dtype=np.float32), 16000)
        with (
            patch.object(dialogue_detection, "load_detectors", return_value=(None, None)),
            patch.object(audio_utils, "clear_vram") as clear_mock,
        ):
            samples = dialogue_detection.dialogue_samples(
                str(wav),
                [],
                None,
                lambda c, sr, vad_model=None: (c, sr, 1.0),
                lambda c, sr: c,
                lambda _: None,
            )
        assert samples == []
        clear_mock.assert_called_once()
