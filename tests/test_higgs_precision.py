"""Offline tests for Higgs precision selection, worker reuse and narration caching."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in globals().items()
                              if name.startswith("test_"))


def test_higgs_model_options():
    with patch.dict(os.environ, DUBBING_AI_WORKER="1"):
        from modules.tts import higgs_engine as higgs
    with (patch.object(higgs, "DEVICE", "cuda"),
          patch.object(higgs.torch.cuda, "is_bf16_supported", return_value=True) as supports,
          patch("transformers.BitsAndBytesConfig") as quantize):
        opts = higgs._higgs_model_options("BF16")
        assert opts["dtype"] == higgs.torch.bfloat16 and "quantization_config" not in opts
        quantize.assert_not_called()
        opts = higgs._higgs_model_options("NF4")
        assert opts["quantization_config"] == quantize.return_value
        assert quantize.call_args.kwargs["bnb_4bit_quant_type"] == "nf4"
        supports.return_value = False
        assert higgs._higgs_model_options("NF4")["dtype"] == higgs.torch.float16
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "Select NF4"):
            higgs._higgs_model_options("BF16")


def test_worker_reloads_only_when_precision_changes():
    from modules import ai_worker
    with patch.dict(os.environ, DUBBING_AI_WORKER="1"):
        from modules.tts import higgs_engine as higgs
        state = {}
        with (patch.object(higgs, "load_higgs_model", side_effect=lambda **kw: kw) as load,
              patch.object(higgs, "synthesize_higgs") as synth,
              patch("modules.tts.clear_vram") as release):
            for mode in ("NF4", "BF16", "BF16", "NF4"):
                args = dict(lang="cs", text="Hello.", spk_id="A", ref_voice_wav=None,
                            output_wav_path="unused.wav", explicit_engine="higgs", higgs_precision=mode)
                ai_worker.dispatch("speech", args, state, Mock())
                assert synth.call_args.args[0]["precision"] == mode
            assert [call.kwargs["precision"] for call in load.call_args_list] == ["NF4", "BF16", "NF4"]
            assert release.call_count == 2


def test_narration_separates_higgs_cache_and_preserves_legacy_keys():
    with patch.dict(os.environ, DUBBING_AI_WORKER="1"):
        from modules import narration_core as core

    def write_piece(**kwargs):
        sf.write(kwargs["output_wav_path"], np.full(4410, .1), 44100)

    assert core.tts_cache_engine("higgs", "NF4") == "higgs"
    assert core.tts_cache_engine("chatterbox", "BF16") == "chatterbox"
    engine = Mock()
    engine.generate_speech.side_effect = write_piece
    with (tempfile.TemporaryDirectory(dir=core.SCRIPT_DIR) as folder,
          patch.object(core, "SCRIPT_DIR", folder), patch.object(tempfile, "tempdir", folder),
          patch.object(core, "convert_to_mp3_160k"), patch.object(core, "get_audio_duration", return_value=.1)):
        for precision, disable in [("NF4", False), ("BF16", False), ("NF4", False), ("BF16", True)]:
            core.synthesize_narration_to_mp3(
                [{"text": "Hello.", "voice_info": {"type": "higgs"}}], "cs", Path(folder) / "test.mp3",
                disable_chunks=disable, active_engine=engine, higgs_precision=precision, log_cb=Mock(),
            )
        assert [c.kwargs["higgs_precision"] for c in engine.generate_speech.call_args_list] == [
            "NF4", "BF16", "BF16"
        ]
