"""Offline procedural unit tests for cli_text_tts.py (Tab 2 CLI parity)."""

import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cli_text_tts
from modules.config import SCRIPT_DIR


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(fn)
        for name, fn in globals().items()
        if name.startswith("test_")
    )


def test_resolve_cli_voice_includes_direct_local_models():
    def_label, def_info = cli_text_tts.resolve_cli_voice("", "cs")
    assert def_info["type"] == "supertonic" and def_info["voice_id"] == "M5", (def_label, def_info)

    h_label, h_info = cli_text_tts.resolve_cli_voice("higgs", "cs")
    assert h_info["type"] == "higgs", (h_label, h_info)
    assert h_label == "Higgs TTS 3", h_label

    c_cs_label, c_cs_info = cli_text_tts.resolve_cli_voice("chatterbox", "cs")
    assert c_cs_info["type"] == "chatterbox", (c_cs_label, c_cs_info)
    assert "Czech" in c_cs_label, c_cs_label

    c_ja_label, c_ja_info = cli_text_tts.resolve_cli_voice("chatterbox", "ja")
    assert c_ja_info["type"] == "chatterbox", (c_ja_label, c_ja_info)
    assert c_ja_label == "Chatterbox V3", c_ja_label


def test_parse_voice_overrides_ranges_and_errors():
    overrides = cli_text_tts.parse_voice_overrides(["1,3-4=F1", "2=higgs"], "cs")
    assert set(overrides.keys()) == {1, 2, 3, 4}, overrides.keys()
    assert overrides[1][1]["voice_id"] == "F1"
    assert overrides[3][1]["voice_id"] == "F1"
    assert overrides[4][1]["voice_id"] == "F1"
    assert overrides[2][1]["type"] == "higgs"

    for bad_spec in ("1F1", "=F1", "1=", "0=F1", "4-2=F1", "abc=F1"):
        try:
            cli_text_tts.parse_voice_overrides([bad_spec], "cs")
            raise AssertionError(f"Expected ValueError for '{bad_spec}'")
        except ValueError:
            pass


def test_extract_sentences_with_chunking():
    raw_srt = (
        "1\n00:00:00,000 --> 00:00:01,500\nFirst sentence.\n\n"
        "2\n00:00:01,500 --> 00:00:03,000\nSecond sentence.\n\n"
        "3\n00:00:03,000 --> 00:00:04,500\nThird sentence.\n"
    )
    single = cli_text_tts.extract_sentences_from_input(raw_text=raw_srt, sentences_per_chunk=1)
    assert len(single) == 3, single

    chunked = cli_text_tts.extract_sentences_from_input(raw_text=raw_srt, sentences_per_chunk=2)
    assert len(chunked) == 2, chunked
    assert "First sentence." in chunked[0] and "Second sentence." in chunked[0], chunked
    assert "Third sentence." in chunked[1], chunked


def test_scan_cli_text_files_recursive_and_exclusions():
    tmp_dir = tempfile.mkdtemp(prefix="_cli_scan_test_", dir=SCRIPT_DIR)
    try:
        nested = os.path.join(tmp_dir, "sub")
        excluded = os.path.join(tmp_dir, "output_narration")
        os.makedirs(nested, exist_ok=True)
        os.makedirs(excluded, exist_ok=True)

        for rel_path in (
            "a.txt",
            "b.srt",
            "c.vtt",
            "requirements.txt",
            "chunk_abc123.txt",
            "notes_cache.txt",
            "video.mp4",
            os.path.join("sub", "deep.txt"),
            os.path.join("output_narration", "ignored.txt"),
        ):
            with open(os.path.join(tmp_dir, rel_path), "w", encoding="utf-8") as f:
                f.write("Hello world.")

        non_rec = cli_text_tts.scan_cli_text_files(tmp_dir, recursive=False)
        non_rec_names = {os.path.basename(p) for p in non_rec}
        assert non_rec_names == {"a.txt", "b.srt", "c.vtt"}, non_rec_names

        rec = cli_text_tts.scan_cli_text_files(tmp_dir, recursive=True)
        rec_names = {os.path.basename(p) for p in rec}
        assert rec_names == {"a.txt", "b.srt", "c.vtt", "deep.txt"}, rec_names

        outside_dir = os.path.dirname(SCRIPT_DIR)
        try:
            cli_text_tts.scan_cli_text_files(outside_dir, recursive=False)
            raise AssertionError("Expected ValueError for path outside SCRIPT_DIR")
        except ValueError:
            pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_main_passes_clone_model_overrides_and_shares_engine():
    calls = []

    def fake_synth(**kwargs):
        calls.append(kwargs)
        return kwargs["output_mp3_path"], 1.25, False

    fake_engine = MagicMock()
    tmp_dir = tempfile.mkdtemp(prefix="_cli_main_test_", dir=SCRIPT_DIR)
    try:
        f1 = os.path.join(tmp_dir, "one.txt")
        f2 = os.path.join(tmp_dir, "two.txt")
        with open(f1, "w", encoding="utf-8") as f:
            f.write("One. Two. Three. Four.")
        with open(f2, "w", encoding="utf-8") as f:
            f.write("Alpha. Beta.")

        with patch.object(cli_text_tts, "synthesize_narration_to_mp3", side_effect=fake_synth), \
             patch.object(cli_text_tts, "DynamicDubbingEngine", return_value=fake_engine) as engine_cls:
            rc = cli_text_tts.main([
                "--input", f1, f2,
                "--lang", "cs",
                "--voice", "M5",
                "--clone-model", "chatterbox",
                "--sentences-per-chunk", "2",
                "--voice-override", "2=F1",
                "--quiet",
            ])

        assert rc == 0, rc
        assert engine_cls.call_count == 1, engine_cls.call_count
        assert fake_engine.unload_model.call_count == 1, fake_engine.unload_model.call_count
        assert len(calls) == 2, len(calls)

        for call in calls:
            assert call["clone_model"] == "chatterbox", call["clone_model"]
            assert call["active_engine"] is fake_engine

        items_f1 = calls[0]["sentence_items"]
        assert len(items_f1) == 2, items_f1
        assert items_f1[0]["voice_info"]["voice_id"] == "M5", items_f1[0]
        assert items_f1[1]["voice_info"]["voice_id"] == "F1", items_f1[1]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
