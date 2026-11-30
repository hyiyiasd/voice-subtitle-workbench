"""Worker policy regressions without importing torch or loading model weights."""
import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def worker():
    path = Path(__file__).parents[1] / "scripts/qwen3_asr_worker.py"
    spec = importlib.util.spec_from_file_location("qwen_worker_alignment_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _region(label, start, end):
    return {"label": label, "start_ms": start, "end_ms": end, "confidence": 0.95}


@pytest.mark.parametrize("text,expected", [
    ("...❤。！？", False), ("\n  ", False), ("あっ...", True),
    ("１２３", True), ("テスト。", True),
])
def test_only_real_pronunciation_targets_use_ctc(worker, text, expected):
    assert worker.has_spoken_text(text) is expected


def test_vocalisation_preflight_requires_high_coverage_and_no_speech(worker):
    assert worker.is_vocalisation_only([_region("vocalisation", 100, 900)], 1000)
    assert not worker.is_vocalisation_only([_region("vocalisation", 100, 500)], 1000)
    assert not worker.is_vocalisation_only([
        _region("vocalisation", 0, 900), _region("speech", 900, 1000),
    ], 1000)
    assert not worker.is_vocalisation_only([_region("silence", 0, 1000)], 1000)
    assert not worker.is_vocalisation_only([], 0)
    assert not worker.is_vocalisation_only(
        [_region("vocalisation", 0, 900)], 1000, speech_detected=True,
    )


def test_punctuation_uses_vocal_intervals_not_a_fabricated_whole_clip(worker):
    result = worker.alignment_result(None, "。", {}, [
        _region("silence", 0, 200), _region("vocalisation", 200, 700),
        _region("silence", 700, 1000),
    ], duration_ms=1000)
    assert result["cues"] == [{"text": "...", "start_ms": 200, "end_ms": 700}]
    assert result["alignment"] == "vocalisation"
    assert "未虚构台词" in result["warnings"][0]


def test_missed_speech_is_explicitly_flagged_and_not_called_precise_ctc(worker):
    result = worker.alignment_result(None, "", {}, [
        _region("speech", 100, 600), _region("vocalisation", 700, 900),
    ], duration_ms=1000)
    assert result["alignment"] == "segment-fallback"
    assert "请复核" in result["warnings"][0]
    assert [cue["text"] for cue in result["cues"]] == ["...", "..."]
    assert result["cues"][0]["start_ms"] == 100


def test_symbols_without_frame_evidence_are_preserved_as_uncertain(worker):
    result = worker.alignment_result(None, "❤", {}, [], duration_ms=1000)
    assert result["alignment"] == "segment-fallback"
    assert result["cues"] == [{"text": "❤", "start_ms": 0, "end_ms": 1000}]
    result = worker.alignment_result(None, "", {}, [], duration_ms=1000)
    assert result["cues"] == []


def test_normal_ctc_keeps_text_and_uses_local_frame_boundary(worker):
    payload = {"upsample": 2, "vocab": {"chars": ["あ"], "blank_index": 0,
                                        "unk_index": 1, "acoustic_only": True}}
    scores = np.full((26, 3), -50, dtype=np.float32)
    scores[:, 0] = 0
    scores[5:10, :] = -50
    scores[5:10, 2] = 0
    result = worker.alignment_result(
        scores, "あ。", payload, [_region("speech", 180, 400)], duration_ms=1000,
    )
    assert result["alignment"] == "ctc-frame"
    assert result["cues"][0]["text"] == "あ。"
    assert abs(result["cues"][0]["start_ms"] - 192) <= 160
    assert abs(result["cues"][0]["end_ms"] - 385) <= 160
    assert result["warnings"] == []


def test_ctc_failure_preserves_text_and_explicit_fallback(worker):
    payload = {"upsample": 2, "vocab": {"chars": ["あ"], "blank_index": 0}}
    result = worker.alignment_result(
        np.zeros((1, 3)), "ああ", payload, [], duration_ms=1000,
    )
    assert result["alignment"] == "segment-fallback"
    assert result["cues"] == [{"text": "ああ", "start_ms": 0, "end_ms": 1000}]


def test_worker_pack_offsets_subtitles_and_frame_events_exactly_once(worker):
    recognizer = worker.Recognizer.__new__(worker.Recognizer)
    recognizer.device = "cuda"
    recognizer.dtype = "torch.bfloat16"
    result = recognizer._pack_result(
        {"cues": [{"text": "...", "start_ms": 200, "end_ms": 700}],
         "warnings": [], "alignment": "vocalisation"},
        [_region("vocalisation", 200, 700)], 9000,
    )
    assert result["candidates"][0]["start_ms"] == 9200
    assert result["candidates"][0]["end_ms"] == 9700
    assert result["frame_events"][0]["start_ms"] == 9200
    assert result["frame_events"][0]["end_ms"] == 9700
    assert result["alignment"] == "vocalisation"


@pytest.mark.parametrize("finish_with_eos", [False, True])
def test_generation_512_check_is_wired_into_worker(worker, monkeypatch, finish_with_eos):
    """Test the actual worker branch, not only the token-count helper."""
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))

    class Tensor:
        def __init__(self, values):
            self.values = np.asarray(values)

        def float(self):
            return self

        def cpu(self):
            return self

        def unsqueeze(self, _axis):
            return self

        def __getitem__(self, key):
            return Tensor(self.values[key])

        def numpy(self):
            return self.values

    class Inputs(dict):
        def to(self, *_args):
            return self

    class Processor:
        decoded = False

        def apply_transcription_request(self, **_kwargs):
            return Inputs(input_ids=np.zeros((1, 2)), input_features=None,
                          input_features_mask=None)

        def decode(self, _tokens, **_kwargs):
            self.decoded = True
            return "あ"

    tokens = [2] * 512
    if finish_with_eos:
        tokens[-1] = 99
    recognizer = worker.Recognizer.__new__(worker.Recognizer)
    recognizer.device, recognizer.dtype = "cuda", "torch.bfloat16"
    recognizer.processor = Processor()
    recognizer.model = SimpleNamespace(
        get_audio_features=lambda **_kwargs: SimpleNamespace(pooler_output=Tensor([0])),
        generate=lambda **_kwargs: np.asarray([[0, 0, *tokens]]),
        generation_config=SimpleNamespace(eos_token_id=99),
    )
    recognizer.head = SimpleNamespace(forward_with_frames=lambda _features: (
        Tensor(np.zeros((1, 26, 3))), None,
    ))
    recognizer.payload = {"upsample": 2, "vocab": {"chars": ["あ"], "blank_index": 0}}
    if not finish_with_eos:
        with pytest.raises(worker.QwenOutputLimitError):
            recognizer._recognize_samples(np.zeros(16000), 16000, 0, 1000)
        assert not recognizer.processor.decoded
    else:
        result = recognizer._recognize_samples(np.zeros(16000), 16000, 0, 1000)
        assert recognizer.processor.decoded
        assert result["candidates"][0]["text"] == "あ"
