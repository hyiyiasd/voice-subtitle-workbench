"""Conservative phrasing and bounded acoustic references; no ASR or model download."""
from __future__ import annotations

import math
import re
import wave
from array import array
from dataclasses import dataclass
from pathlib import Path

from .domain import Segment

PROSODY_VERSION = 2
_SENTENCE_END = re.compile(r'[。！？!?…~～.][」』"”’）)]*$')
_NONVERBAL = re.compile(r"[\W_啊嗯唔呜哼哈哦噢呀诶欸]+", re.UNICODE)
_SPEAKER = re.compile(r"^\s*[^，。！？!?：:\s]{1,12}[：:]")


@dataclass(frozen=True, slots=True)
class RenderUnit:
    cues: tuple[Segment, ...]

    @property
    def segment(self) -> Segment:
        text = ""
        for cue in self.cues:
            part = cue.source_text.replace("\n", " ").strip()
            # Chinese subtitle fragments may split a word; do not invent a pause.
            if text and part and text[-1].isascii() and text[-1].isalnum() and part[0].isascii():
                text += " "
            text += part
        return Segment(
            id=self.cues[0].id, start_ms=self.cues[0].start_ms,
            end_ms=self.cues[-1].end_ms, source_text=text, language="zh",
        )

    @property
    def cue_ids(self) -> list[str]:
        return [cue.id for cue in self.cues]


def build_render_units(segments: list[Segment], *, coherent: bool) -> list[RenderUnit]:
    units: list[RenderUnit] = []
    for cue in segments:
        if units and coherent:
            previous = units[-1]
            last = previous.cues[-1]
            left, right = last.source_text.strip(), cue.source_text.strip()
            if (
                len(previous.cues) < 3
                and 0 <= cue.start_ms - last.end_ms <= 200
                and cue.end_ms - previous.cues[0].start_ms <= 10_000
                and len(previous.segment.source_text) + len(right) <= 60
                and left and right
                and not _SENTENCE_END.search(left)
                and not _NONVERBAL.fullmatch(left)
                and not _NONVERBAL.fullmatch(right)
                and not any(_SPEAKER.match(item.source_text) for item in (*previous.cues, cue))
            ):
                units[-1] = RenderUnit((*previous.cues, cue))
                continue
        units.append(RenderUnit((cue,)))
    return units


def reference_window(
    vocals: Path, start_ms: int, end_ms: int,
) -> tuple[tuple[int, int] | None, str]:
    """Trim near-silence *inside* the supplied bounds, never borrow another cue.

    RMS is an acoustic sanity check, not speech/emotion recognition. A relative
    threshold preserves quiet/whispered material; exact silence and brief clicks
    must not be presented as usable emotion references.
    """
    with wave.open(str(vocals), "rb") as source:
        if source.getsampwidth() != 2:
            raise ValueError("情绪参考需要 PCM 16-bit WAV。")
        rate, channels = source.getframerate(), source.getnchannels()
        start_frame = max(0, min(source.getnframes(), round(start_ms * rate / 1000)))
        end_frame = max(start_frame, min(source.getnframes(), round(end_ms * rate / 1000)))
        # IndexTTS uses at most 15 seconds; prefer the central part of a long cue.
        if end_frame - start_frame > 15 * rate:
            start_frame += (end_frame - start_frame - 15 * rate) // 2
            end_frame = start_frame + 15 * rate
        source.setpos(start_frame)
        samples = array("h")
        samples.frombytes(source.readframes(end_frame - start_frame))
    block_frames = max(1, round(rate * 0.02))
    block_samples = block_frames * channels
    levels = [
        math.sqrt(sum(value * value for value in block) / len(block))
        for offset in range(0, len(samples), block_samples)
        if (block := samples[offset:offset + block_samples])
    ]
    peak = max(levels, default=0.0)
    threshold = max(1.5, peak * 0.02)
    active = [index for index, level in enumerate(levels) if level > threshold]
    if len(active) * 20 < 200 or len(active) < len(levels) * 0.1:
        return None, "原声参考过短或接近静音，已回退目标音色参考"
    first = max(0, active[0] * block_frames - round(rate * 0.08))
    last = min(end_frame - start_frame, (active[-1] + 1) * block_frames + round(rate * 0.08))
    if last - first < round(rate * 0.4):
        return None, "有效原声参考不足 0.4 秒，已回退目标音色参考"
    return (
        (round((start_frame + first) * 1000 / rate), round((start_frame + last) * 1000 / rate)),
        "",
    )
