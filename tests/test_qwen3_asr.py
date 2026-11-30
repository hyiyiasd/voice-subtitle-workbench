import json

import numpy as np
import pytest
from test_vad_models_transcription import _paths

from voice_subtitle_translator.gui.model_manager_dialog import ModelManagerDialog
from voice_subtitle_translator.model_manager import ModelManager
from voice_subtitle_translator.qwen3_alignment import align_characters, subtitle_cues
from voice_subtitle_translator.qwen3_chunking import (
    QwenOutputLimitError,
    output_was_truncated,
    recognize_adaptively,
)
from voice_subtitle_translator.qwen3_runtime import Qwen3ASRRuntime


def test_ctc_repeated_characters_punctuation_unknown_and_gaps():
    vocab = {"chars": ["あ", "い"], "blank_index": 0, "unk_index": 1, "acoustic_only": True}
    scores = np.full((10, 4), -50, dtype=np.float32)
    scores[:, 0] = 0
    for frame, label in [(1, 2), (3, 2), (8, 1)]:
        scores[frame, :] = -50
        scores[frame, label] = 0
    characters = align_characters(scores, "ああ、字。", vocab, frame_ms=100)
    assert "".join(c["text"] for c in characters) == "ああ、字。"
    assert [(c["start_ms"], c["end_ms"]) for c in characters] == [
        (100, 200), (300, 400), (400, 400), (800, 900), (900, 900),
    ]
    cues = subtitle_cues(characters, duration_ms=1000)
    assert [c["text"] for c in cues] == ["ああ、", "字。"]
    assert all(0 <= c["start_ms"] < c["end_ms"] <= 1000 for c in cues)


def test_impossible_ctc_path_is_rejected_instead_of_fabricated():
    vocab = {"chars": ["あ"], "blank_index": 0, "acoustic_only": True}
    with pytest.raises(ValueError, match="有效对齐"):
        align_characters(np.zeros((2, 3)), "ああ", vocab, frame_ms=100)
    assert align_characters(np.zeros((2, 3)), "。", vocab, frame_ms=100) == []
    assert subtitle_cues([], duration_ms=1000) == []


def test_cue_length_boundary_and_duration_clamp_preserve_text():
    characters = [{"text": "あ", "start_ms": i*100, "end_ms": (i+1)*100} for i in range(40)]
    cues = subtitle_cues(characters, duration_ms=3900)
    assert len(cues) == 2
    assert "".join(c["text"] for c in cues) == "あ" * 40
    assert cues[-1]["end_ms"] == 3900


def test_runtime_requires_deployment_and_uses_isolated_offline_worker(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    runtime = Qwen3ASRRuntime(paths)
    assert not runtime.is_ready()
    with pytest.raises(RuntimeError, match="不需要重新下载"):
        runtime.worker()
    runtime.python.parent.mkdir(parents=True)
    runtime.python.write_bytes(b"test Python")
    marker = runtime.root / "deployment.json"
    marker.write_text(json.dumps({"engine": "qwen3-asr-native"}), encoding="utf-8")
    assert runtime.is_ready()
    captured = []
    monkeypatch.setattr(
        "voice_subtitle_translator.qwen3_runtime.WorkerClient",
        lambda **kwargs: captured.append(kwargs) or "worker",
    )
    assert runtime.worker() == "worker"
    assert captured[0]["command"][0] == str(runtime.python)
    assert captured[0]["env_overrides"]["HF_HUB_OFFLINE"] == "1"
    assert captured[0]["env_overrides"]["PYTHONPATH"] == ""
    assert captured[0]["log_name"] == "qwen3-asr.log"


def test_ready_qwen_can_be_applied_without_changing_translation(qtbot, tmp_path, monkeypatch):
    from pathlib import Path

    paths = _paths(tmp_path)
    runtime = Qwen3ASRRuntime(paths)
    runtime.python.parent.mkdir(parents=True)
    runtime.python.write_bytes(b"test Python")
    (runtime.root / "deployment.json").write_text('{"engine":"qwen3-asr-native"}')
    manager = ModelManager(paths, Path(__file__).parents[1] / "models/manifest.json")
    monkeypatch.setattr(manager, "is_installed", lambda value: value == "qwen3-asr-ja-anime")
    dialog = ModelManagerDialog(manager, offline=True)
    qtbot.addWidget(dialog)
    row = next(row for row in range(dialog.table.rowCount())
               if dialog.table.item(row, 0).data(256) == "qwen3-asr-ja-anime")
    dialog.table.selectRow(row)
    assert dialog.download_button.text() == "应用所选"
    assert dialog.download_button.isEnabled()
    dialog.download_button.click()
    assert dialog.selected_asr_model_id == "qwen3-asr-ja-anime"
    assert dialog.selected_translation_model_path == ""


@pytest.mark.parametrize("tokens,limit,eos,expected", [
    ([1, 2], 3, [7, 8], False),
    ([1, 2, 8], 3, [7, 8], False),
    ([1, 2, 7], 3, 7, False),
    ([1, 2, 3], 3, [7, 8], True),
    ([1, 2, 3], 3, None, True),
])
def test_output_limit_checks_eos_instead_of_count_alone(tokens, limit, eos, expected):
    assert output_was_truncated(tokens, limit, eos) is expected


def test_adaptive_recovery_retries_only_failed_branches_without_pcm_loss():
    samples = np.arange(12_001)
    calls = []
    leaves = []
    retries = []

    def infer(audio, rate, start, end):
        calls.append((start, end))
        if end - start > 6000 or (start == 16_000 and end == 22_001):
            raise QwenOutputLimitError("truncated parent text must never be accepted")
        leaves.append(audio.copy())
        return {"candidates": [{"start_ms": start, "end_ms": end, "text": str(start)}],
                "warnings": [], "device": "cuda", "dtype": "bf16", "alignment": "ctc"}

    result = recognize_adaptively(
        samples, 1000, 10_000, 22_001, infer,
        on_retry=lambda start, end, depth: retries.append((start, end, depth)),
    )
    assert calls == [(10000, 22001), (10000, 16000), (16000, 22001),
                     (16000, 19000), (19000, 22001)]
    assert np.array_equal(np.concatenate(leaves), samples)
    assert [(c["start_ms"], c["end_ms"]) for c in result["candidates"]] == [
        (10000, 16000), (16000, 19000), (19000, 22001),
    ]
    assert result["split_retries"] == len(retries) == 2
    assert result["alignment"] == "ctc"


def test_adaptive_recovery_has_hard_bounds_and_reports_failed_time():
    calls = []

    def truncated(audio, rate, start, end):
        calls.append((start, end))
        raise QwenOutputLimitError("limit")

    with pytest.raises(QwenOutputLimitError, match="10.000–11.500"):
        recognize_adaptively(np.zeros(12000), 1000, 10000, 22000, truncated)
    assert calls == [(10000, 22000), (10000, 16000), (10000, 13000), (10000, 11500)]
    calls.clear()
    with pytest.raises(QwenOutputLimitError, match="没有写入截断文字"):
        recognize_adaptively(np.zeros(12000), 1000, 10000, 22000, truncated, max_depth=1)
    assert len(calls) == 2


def test_adaptive_recovery_does_not_retry_other_errors_or_return_partial_success():
    calls = []

    def infer(audio, rate, start, end):
        calls.append(start)
        if start == 0 and end > 6000:
            raise QwenOutputLimitError("limit")
        if start > 0:
            raise RuntimeError("cancelled or CUDA failure")
        return {"candidates": [{"start_ms": start, "end_ms": end, "text": "complete"}]}

    with pytest.raises(RuntimeError, match="cancelled or CUDA failure"):
        recognize_adaptively(np.zeros(12000), 1000, 0, 12000, infer)
    assert calls == [0, 0, 6000]
