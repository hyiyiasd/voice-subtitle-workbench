from __future__ import annotations

import numpy as np
import pytest

from voice_subtitle_translator.qwen3_chunking import (
    QwenOutputLimitError,
    output_was_truncated,
    recognize_adaptively,
)


@pytest.mark.parametrize("eos", [7, np.int64(7), [6, 7], (6, 7), {6, 7}])
def test_512_tokens_with_a_real_eos_are_complete(eos):
    assert not output_was_truncated([3] * 511 + [7], 512, eos)


@pytest.mark.parametrize("eos", [None, 7, [6, 7]])
def test_512_tokens_without_a_final_eos_are_truncated(eos):
    assert output_was_truncated([3] * 512, 512, eos)


def test_short_and_empty_outputs_are_not_mistaken_for_the_limit():
    assert not output_was_truncated([], 512, None)
    assert not output_was_truncated([3] * 511, 512, 7)
    with pytest.raises(ValueError, match="positive"):
        output_was_truncated([], 0, 7)


def _result(start, end, alignment="ctc", *, confidence=0.9):
    return {
        "candidates": [{"start_ms": start, "end_ms": end, "text": "..."}],
        "frame_events": [{"start_ms": start + 100, "end_ms": end - 100,
                          "label": "vocalisation", "confidence": confidence}],
        "alignment": alignment,
        "warnings": [f"leaf {start}"],
        "device": "cuda",
        "dtype": "torch.bfloat16",
    }


def test_nested_split_preserves_every_sample_and_absolute_frame_event():
    original = np.arange(12_001, dtype=np.float32)
    calls, leaves, leaf_results, retries = [], [], [], []

    def infer(samples, rate, start, end):
        assert rate == 1000
        calls.append((start, end))
        if end - start > 6000 or (start == 16_000 and end == 22_001):
            raise QwenOutputLimitError("never accept this parent output")
        leaves.append(samples.copy())
        result = _result(start, end, "vocalisation" if start >= 16_000 else "ctc")
        leaf_results.append(result)
        return result

    result = recognize_adaptively(
        original, 1000, 10_000, 22_001, infer,
        on_retry=lambda start, end, depth: retries.append((start, end, depth)),
    )

    assert calls == [(10_000, 22_001), (10_000, 16_000), (16_000, 22_001),
                     (16_000, 19_000), (19_000, 22_001)]
    assert np.array_equal(np.concatenate(leaves), original)
    assert result["frame_events"] == [event for leaf in leaf_results
                                      for event in leaf["frame_events"]]
    assert [(event["start_ms"], event["end_ms"]) for event in result["frame_events"]] == [
        (10_100, 15_900), (16_100, 18_900), (19_100, 21_901),
    ]
    assert result["alignment"] == "ctc-frame"
    assert result["split_retries"] == len(retries) == 2
    assert result["device"] == "cuda"
    assert result["dtype"] == "torch.bfloat16"
    assert len(result["warnings"]) == 5  # Three leaf warnings and two recovered splits.


@pytest.mark.parametrize(("first", "second", "expected"), [
    ("ctc", "ctc", "ctc"),
    ("vocalisation", "vocalisation", "vocalisation"),
    ("ctc", "vocalisation", "ctc-frame"),
    ("vocalisation", "ctc", "ctc-frame"),
    ("ctc-frame", "ctc", "ctc-frame"),
    ("ctc-frame", "vocalisation", "ctc-frame"),
    ("segment-fallback", "vocalisation", "segment-fallback"),
    ("ctc-frame", "segment-fallback", "segment-fallback"),
])
def test_split_alignment_status_preserves_speech_and_vocalisation(first, second, expected):
    def infer(samples, rate, start, end):
        if end - start > 2000:
            raise QwenOutputLimitError("limit")
        return _result(start, end, first if start == 0 else second)

    result = recognize_adaptively(np.zeros(4000), 1000, 0, 4000, infer)
    assert result["alignment"] == expected


def test_successful_unsplit_result_is_returned_without_mutation():
    expected = _result(100, 2100, "vocalisation")
    result = recognize_adaptively(np.zeros(2000), 1000, 100, 2100,
                                  lambda *_args: expected)
    assert result is expected
    assert "split_retries" not in result


def test_legacy_children_without_frame_events_still_merge():
    def infer(samples, rate, start, end):
        if end - start > 2000:
            raise QwenOutputLimitError("limit")
        return {"candidates": [{"start_ms": start, "end_ms": end, "text": "台詞"}]}

    result = recognize_adaptively(np.zeros(4000), 1000, 0, 4000, infer)
    assert result["frame_events"] == []
    assert len(result["candidates"]) == 2


@pytest.mark.parametrize("message", ["CUDA out of memory", "CPU inference failed", "cancelled"])
def test_non_limit_failures_are_never_retried(message):
    calls = []

    def infer(*_args):
        calls.append(True)
        raise RuntimeError(message)

    with pytest.raises(RuntimeError, match=message):
        recognize_adaptively(np.zeros(16_000), 1000, 0, 16_000, infer)
    assert len(calls) == 1


def test_depth_is_bounded_and_never_returns_a_partial_success():
    calls = []

    def infer(samples, rate, start, end):
        calls.append((start, end))
        if start == 0 and end == 8000:
            raise QwenOutputLimitError("parent limit")
        if start >= 4000:
            raise QwenOutputLimitError("right side still fails")
        return _result(start, end)

    with pytest.raises(QwenOutputLimitError, match="4.000–6.000"):
        recognize_adaptively(np.zeros(8000), 1000, 0, 8000, infer, max_depth=2)
    assert calls == [(0, 8000), (0, 4000), (4000, 8000), (4000, 6000)]


def test_minimum_chunk_length_bounds_retry_even_when_depth_is_large():
    calls = []

    def infer(samples, rate, start, end):
        calls.append((start, end))
        raise QwenOutputLimitError("limit")

    with pytest.raises(QwenOutputLimitError, match="5.000–6.500"):
        recognize_adaptively(np.zeros(12_000), 1000, 5000, 17_000, infer, max_depth=30)
    assert calls == [(5000, 17_000), (5000, 11_000), (5000, 8000), (5000, 6500)]
