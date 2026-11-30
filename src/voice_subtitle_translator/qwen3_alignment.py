"""CPU CTC alignment and subtitle grouping; no torch/Qt import in the GUI."""
from __future__ import annotations

import unicodedata

import numpy as np


def align_characters(log_probs, text: str, vocab: dict, *, frame_ms: float) -> list[dict]:
    text = unicodedata.normalize("NFKC", text)
    lookup = {char: index + 2 for index, char in enumerate(vocab["chars"])}
    units = [char for char in text if not char.isspace()]
    acoustic = [
        char for char in units
        if not (vocab.get("acoustic_only", False) and unicodedata.category(char).startswith("P"))
    ]
    if not acoustic:
        return []
    if not np.isfinite(frame_ms) or frame_ms <= 0:
        raise ValueError("CTC 帧时长必须是正数。")
    targets = [lookup.get(char, int(vocab.get("unk_index", 1))) for char in acoustic]
    blank = int(vocab.get("blank_index", 0))
    states = np.full(2 * len(targets) + 1, blank, dtype=np.int64)
    states[1::2] = targets
    scores = np.asarray(log_probs, dtype=np.float32)
    if scores.ndim != 2 or np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError("CTC 概率必须是有效的二维对数概率。")
    frames, classes = scores.shape
    if (frames < len(targets) or min(targets + [blank]) < 0
            or max(targets + [blank]) >= classes):
        raise ValueError("CTC 帧数或词表不足，无法对齐字幕。")
    previous = np.full(len(states), -np.inf, dtype=np.float32)
    previous[0] = scores[0, blank]
    previous[1] = scores[0, targets[0]]
    parents = np.zeros((frames, len(states)), dtype=np.uint8)
    skip_allowed = (states != blank) & (states != np.roll(states, 2))
    skip_allowed[:2] = False
    for frame in range(1, frames):
        step = np.r_[-np.inf, previous[:-1]]
        skip = np.r_[-np.inf, -np.inf, previous[:-2]]
        skip[~skip_allowed] = -np.inf
        options = np.stack((previous, step, skip))
        choices = options.argmax(axis=0)
        parents[frame] = choices
        previous = options[choices, np.arange(len(states))] + scores[frame, states]
    state = len(states) - 1 if previous[-1] >= previous[-2] else len(states) - 2
    if not np.isfinite(previous[state]):
        raise ValueError("CTC 无法找到覆盖全文的有效对齐路径。")
    spans: dict[int, list[int]] = {}
    for frame in range(frames - 1, -1, -1):
        if state % 2:
            index = state // 2
            if index not in spans:
                spans[index] = [frame, frame + 1]
            else:
                spans[index][0] = frame
        if frame:
            state -= int(parents[frame, state])
    if len(spans) != len(targets):
        raise ValueError("CTC 对齐未覆盖所有字符。")
    result = []
    index = 0
    cursor = 0
    for char in units:
        punctuation = vocab.get("acoustic_only", False) and (
            unicodedata.category(char).startswith("P")
        )
        if punctuation:
            start = end = cursor
        else:
            first, last = spans[index]
            start, end = round(first * frame_ms), round(last * frame_ms)
            cursor = end
            index += 1
        result.append({"text": char, "start_ms": start, "end_ms": end})
    return result


def subtitle_cues(characters: list[dict], *, duration_ms: int) -> list[dict]:
    """Split on measured gaps, sentence punctuation, duration or readable length."""
    if duration_ms <= 0:
        return []
    cues: list[dict] = []
    pending: list[dict] = []

    def flush() -> None:
        if not pending:
            return
        acoustic = [item for item in pending if item["end_ms"] > item["start_ms"]]
        if acoustic:
            start = max(0, min(acoustic[0]["start_ms"], duration_ms - 1))
            end = min(duration_ms, max(start + 1, acoustic[-1]["end_ms"]))
            cues.append({"text": "".join(item["text"] for item in pending),
                         "start_ms": start, "end_ms": end})
        pending.clear()

    for item in characters:
        audible = item["end_ms"] > item["start_ms"]
        if pending and audible:
            previous_end = max(value["end_ms"] for value in pending)
            first_start = pending[0]["start_ms"]
            if (
                item["start_ms"] - previous_end >= 350
                or len(pending) >= 28
                or item["end_ms"] - first_start > 6_000
                or pending[-1]["text"] in "。！？!?"
            ):
                flush()
        pending.append(item)
    flush()
    return cues


def frame_regions(
    probabilities, frame_classes, *, frame_ms: float, duration_ms: int,
) -> list[dict]:
    """Locate confidently classified sound events, independently of CTC blanks.

    The v3 head stores its class order in ``frame_classes``. Uncertain frames are
    not silently reinterpreted as silence. Only short *uncertain* gaps between
    the same class can be bridged; a competing confident class is never crossed.
    These are event intervals, not synthetic character/word timestamps.
    """
    if not np.isfinite(frame_ms) or frame_ms <= 0:
        raise ValueError("声音分类帧时长必须是正数。")
    labels = list(frame_classes)
    if len(labels) != 3 or set(labels) != {"silence", "vocalisation", "speech"}:
        raise ValueError("声音分类必须提供 silence、vocalisation、speech 的实际类别顺序。")
    scores = np.asarray(probabilities, dtype=np.float32)
    if scores.ndim != 2 or scores.shape[1] != len(labels):
        raise ValueError("声音分类概率的维度与类别数量不一致。")
    if (not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()
            or (scores.shape[0] and not np.allclose(scores.sum(axis=1), 1, atol=1e-3))):
        raise ValueError("声音分类概率必须有限、非负且每帧合计为 1。")
    if duration_ms <= 0 or not scores.shape[0]:
        return []

    best = scores.argmax(axis=1)
    confidence = scores[np.arange(len(scores)), best]
    runner_up = np.partition(scores, -2, axis=1)[:, -2]
    thresholds = np.asarray(
        [0.70 if label == "silence" else 0.60 for label in labels], dtype=np.float32,
    )
    confident = (confidence >= thresholds[best]) & (confidence - runner_up >= 0.10)
    selected = np.where(confident, best, -1)

    # Bridge at most 80 ms, and only when the head did not identify another
    # sound class in the gap. Do this before removing brief events so a short
    # but confidently different sound is never mistaken for an uncertain gap.
    cursor = 0
    while cursor < len(selected):
        if selected[cursor] != -1:
            cursor += 1
            continue
        first = cursor
        while cursor < len(selected) and selected[cursor] == -1:
            cursor += 1
        if (first > 0 and cursor < len(selected) and (cursor - first) * frame_ms <= 80
                and selected[first - 1] == selected[cursor]):
            selected[first:cursor] = selected[cursor]

    result = []
    cursor = 0
    while cursor < len(selected):
        first = cursor
        category = int(selected[cursor])
        while cursor < len(selected) and selected[cursor] == category:
            cursor += 1
        if category == -1:
            continue
        start = max(0, round(first * frame_ms))
        end = min(duration_ms, round(cursor * frame_ms))
        if end - start < 80:
            continue
        result.append({
            "label": labels[category], "start_ms": start, "end_ms": end,
            "confidence": float(scores[first:cursor, category].mean()),
        })
    return result


def refine_cue_boundaries(cues: list[dict], regions: list[dict], *, duration_ms: int) -> list[dict]:
    """Conservatively trim/extend CTC cue edges using nearby speech evidence.

    Each edge can move at most 160 ms. A speech region must substantially
    overlap the original cue, and an adjustment cannot cross a neighbouring
    cue. Missing/uncertain evidence leaves the original timing and text alone.
    No word timestamps are inferred from event duration.
    """
    result = [dict(cue) for cue in cues]
    if not result or duration_ms <= 0:
        return result
    speech = [
        (max(0, int(region["start_ms"])), min(duration_ms, int(region["end_ms"])))
        for region in regions
        if region.get("label") == "speech" and region.get("confidence", 0) >= 0.65
        and 0 <= region["start_ms"] < region["end_ms"] <= duration_ms
    ]
    for index, (cue, refined) in enumerate(zip(cues, result, strict=True)):
        start, end = int(cue["start_ms"]), int(cue["end_ms"])
        if not 0 <= start < end <= duration_ms:
            continue
        minimum_overlap = min(80, (end - start) / 4)
        evidence = [
            (first, last) for first, last in speech
            if min(end, last) - max(start, first) >= minimum_overlap
        ]
        # Use the preceding *refined* end: two independent adjustments must
        # not each consume the same inter-cue gap and create a new overlap.
        left_limit = max(0, int(result[index - 1]["end_ms"])) if index else 0
        right_limit = (min(duration_ms, int(cues[index + 1]["start_ms"]))
                       if index + 1 < len(cues) else duration_ms)
        starts = [first for first, _ in evidence
                  if abs(first - start) <= 160 and left_limit <= first < end]
        ends = [last for _, last in evidence
                if abs(last - end) <= 160 and start < last <= right_limit]
        new_start = min(starts, key=lambda value: abs(value - start)) if starts else start
        new_end = min(ends, key=lambda value: abs(value - end)) if ends else end
        if new_start < new_end:
            refined["start_ms"], refined["end_ms"] = new_start, new_end
    return result
