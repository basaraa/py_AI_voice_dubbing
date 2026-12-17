"""Exercise process boundaries without downloading models or opening windows."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from modules import ai_worker as jobs


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in globals().items()
                              if name.startswith("test_"))


def test_analysis_exits_and_keeps_shared_subtitle_objects():
    with tempfile.TemporaryDirectory(dir=jobs.ROOT) as folder:
        audio = Path(folder) / "silence.wav"
        sf.write(audio, np.zeros(48000, dtype=np.float32), 16000)
        segments = [dict(text="Žltý", start=0., end=2.)]
        worker = jobs.start_worker
        processes = []

        def track_worker():
            processes.append(worker())
            return processes[-1]

        with (patch.dict(os.environ, HF_HOME=folder, HF_HUB_CACHE=folder, TORCH_HOME=folder,
                         HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
              patch.object(jobs, "start_worker", track_worker)):
            lines, speakers = jobs.analyze(audio, segments, folder, Mock())
        assert len(processes) == 1 and processes[0].poll() == 0
        speaker = speakers[lines[0]["speaker"]]
        assert lines[0]["text"] == "Žltý"
        assert speaker["segments"][0] is lines[0]
        assert sf.info(speaker["preview_file"]).frames == 32000
        assert jobs.memory_status() == "AI: Idle"


def test_reuse_synthesis_worker_then_release_it():
    with tempfile.TemporaryDirectory(dir=jobs.ROOT) as folder:
        worker = jobs.start_worker()
        try:
            for i in range(2):
                output = Path(folder) / f"clip{i}.wav"
                jobs.request(worker, "speech", Mock(), lang="cs", text="", spk_id="Narrator",
                             ref_voice_wav=None, output_wav_path=output)
                assert sf.info(output).frames > 0
                assert worker.poll() is None
        finally:
            jobs.stop_worker(worker)
        assert worker.poll() == 0
        assert jobs.memory_status() == "AI: Idle"


def test_worker_exits_on_error():
    worker = jobs.start_worker()
    with patch.object(jobs, "start_worker", return_value=worker):
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "Unknown AI job"):
            jobs.run_job("invalid", Mock())
    assert worker.poll() == 0
    assert jobs.memory_status() == "AI: Idle"


def test_mix_worker_preserves_background_and_releases_memory():
    with tempfile.TemporaryDirectory(dir=jobs.ROOT) as folder:
        original = Path(folder) / "original.wav"
        output = Path(folder) / "output.wav"
        signal = np.sin(np.arange(72000) * 0.1) * .1
        sf.write(original, np.column_stack((signal, signal)), 24000)
        jobs.run_job("mix", Mock(), original=original, background=original, vocals=original,
                     output=output, duration=3., items=[], dlg_vol=.9, bg_vol=1., ducking=0.)
        mixed, rate = sf.read(output)
        assert rate == 24000
        np.testing.assert_allclose(mixed, signal, atol=1/32768)
        assert jobs.memory_status() == "AI: Idle"
