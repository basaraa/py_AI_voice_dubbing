"""Offline checks for incomplete dubbing output."""
import io
import os
import unittest
from unittest.mock import patch

import numpy as np


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in globals().items()
                              if name.startswith("test_"))


def check(samples, text, fitted=False):
    with patch.dict(os.environ, DUBBING_AI_WORKER="1"):
        from modules.mixer import dub_audio_problem, sf
    wav = io.BytesIO()
    sf.write(wav, samples, 24000, format="WAV")
    wav.seek(0)
    return dub_audio_problem(wav, text, fitted)


def test_short_fragment_cannot_replace_long_dialogue():
    text = "word " * 32
    assert check(np.ones(6720) * .1, text)
    assert check(np.ones(5419) * .1, text, fitted=True)
    assert check(np.ones(6720) * .1, "Jo.") is None
    assert check(np.ones(24000 * 9) * .1, text) is None


def test_silence_cannot_pad_a_fragment():
    samples = np.zeros(24000 * 9)
    assert check(samples, "Hello")
    samples[48000:54720] = .1
    assert check(samples, "word " * 32, fitted=True)


def test_fitted_audio_allows_playback_speedup():
    samples = np.ones(19000) * .1
    assert check(samples, "a" * 36)
    assert check(samples, "a" * 36, fitted=True) is None
