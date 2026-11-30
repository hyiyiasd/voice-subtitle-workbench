"""Bounded, lossless audio splitting for Qwen ASR output-limit recovery."""
from __future__ import annotations

from numbers import Integral


class QwenOutputLimitError(RuntimeError):
    pass


def output_was_truncated(token_ids, limit: int, eos_token_ids) -> bool:
    if limit < 1:
        raise ValueError("The generation token limit must be positive")
    if len(token_ids) < limit:
        return False
    if eos_token_ids is None:
        endings = set()
    elif isinstance(eos_token_ids, Integral):
        endings = {int(eos_token_ids)}
    else:
        endings = {int(token) for token in eos_token_ids}
    return int(token_ids[-1]) not in endings


def _combined_alignment(first: dict, second: dict) -> str:
    """Keep degraded text timing visible without degrading vocalisation events."""
    alignments = {first.get("alignment"), second.get("alignment")}
    if "segment-fallback" in alignments:
        return "segment-fallback"
    if alignments == {"vocalisation"}:
        return "vocalisation"
    if "ctc-frame" in alignments or "vocalisation" in alignments:
        return "ctc-frame"
    return "ctc"


def recognize_adaptively(
    samples, sample_rate: int, start_ms: int, end_ms: int, recognize,
    *, on_retry=None, min_duration_ms: int = 1500, max_depth: int = 4, _depth: int = 0,
) -> dict:
    """Never return the truncated parent text; only combine completed child results.

    Children partition the original PCM array exactly, without trimming, padding,
    overlap, or resampling. The recognizer receives absolute subtitle offsets.
    """
    try:
        return recognize(samples, sample_rate, start_ms, end_ms)
    except QwenOutputLimitError as exc:
        minimum_samples = round(min_duration_ms * sample_rate / 1000)
        if len(samples) < 2 * minimum_samples or _depth >= max_depth:
            raise QwenOutputLimitError(
                f"Qwen3-ASR 在 {start_ms / 1000:.3f}–{end_ms / 1000:.3f} 秒的短片段"
                "中仍达到输出上限，可能存在重复识别或噪声；已停止有限重试。"
                "没有写入截断文字，此前已完成片段仍保留。"
            ) from exc
        midpoint = len(samples) // 2
        split_ms = start_ms + round(midpoint * 1000 / sample_rate)
        if on_retry:
            on_retry(start_ms, end_ms, _depth + 1)
        options = dict(on_retry=on_retry, min_duration_ms=min_duration_ms,
                       max_depth=max_depth, _depth=_depth + 1)
        first = recognize_adaptively(
            samples[:midpoint], sample_rate, start_ms, split_ms, recognize, **options,
        )
        second = recognize_adaptively(
            samples[midpoint:], sample_rate, split_ms, end_ms, recognize, **options,
        )
        warnings = [*first.get("warnings", []), *second.get("warnings", [])]
        warnings.append(
            f"{start_ms / 1000:.3f}–{end_ms / 1000:.3f} 秒片段达到生成上限，"
            "已自动拆小重试并恢复完整结果"
        )
        return {
            "candidates": [*first["candidates"], *second["candidates"]],
            # Each child already uses absolute media timestamps. Re-offsetting
            # these events would shift them twice after a nested split.
            "frame_events": [*first.get("frame_events", []), *second.get("frame_events", [])],
            "warnings": warnings,
            "device": first.get("device"), "dtype": first.get("dtype"),
            "alignment": _combined_alignment(first, second),
            "split_retries": 1 + first.get("split_retries", 0) + second.get("split_retries", 0),
        }
