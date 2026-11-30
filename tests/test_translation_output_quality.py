from __future__ import annotations

import pytest

from voice_subtitle_translator.providers.output_quality import (
    has_excessive_repetition,
    translation_text_limit,
)


@pytest.mark.parametrize(
    ("source", "expected"),
    [("", 48), ("あ" * 6, 48), ("あ" * 7, 52), ("あ" * 122, 512), ("あ" * 1000, 512)],
)
def test_translation_text_limit_is_bounded(source: str, expected: int) -> None:
    assert translation_text_limit(source) == expected


@pytest.mark.parametrize(
    ("source", "translated"),
    [
        ("待って", "等一下。"),
        ("本当に？", "真的吗？真的。"),
        ("ありがとう。", "谢谢，谢谢你。"),
        ("だめ" * 2, "不行" * 2),
        ("だめ" * 2, "不行" * 3),
        ("ん" * 10, "嗯" * 10),
        ("だめ" * 10, "不行" * 10),
        ("ん" * 10, "嗯" * 12),
        ("待って", "等" * 24),
        # A small repeated phrase in a much longer, otherwise varied answer
        # is not sufficient evidence for this deliberately narrow loop check.
        ("話して", "好的" * 6 + "我会把刚才那句话重新完整说给你听，请仔细听清楚。"),
        # A long but non-repeating paraphrase belongs to other quality checks.
        ("はい", "好的，我明白你的意思了，现在就按你刚才说的步骤开始处理。"),
    ],
)
def test_reasonable_translations_and_source_repetition_are_not_rejected(
    source: str, translated: str
) -> None:
    assert not has_excessive_repetition(source, translated)


@pytest.mark.parametrize(
    ("source", "translated"),
    [
        ("ん", "嗯" * 80),
        ("だめ", "不行" * 80),
        ("だめ" * 10, "不行" * 80),
        ("待って", "请等一下" * 80),
        ("待って", "开始。" + "请等一下" * 80 + "。结束"),
        ("待って", "请，等、一下！" * 80),
        ("ＡＢ", "ＣＤ" * 80),
        ("待って", "abcdefghijklmnop" * 80),
        ("ん" * 10, "嗯" * 31),
    ],
)
def test_long_amplified_contiguous_loops_are_rejected(source: str, translated: str) -> None:
    assert has_excessive_repetition(source, translated)


@pytest.mark.parametrize(
    ("source", "translated"),
    [
        ("", ""),
        (" \t\n", "嗯" * 80),
        ("...❤", "嗯" * 80),
        ("ん", " \t\n"),
        ("ん", "...！？❤" * 80),
        ("ん", "❤️" * 80),
        ("ん", "\u200b" * 80),
        ("ん", "\u0301" * 80),
    ],
)
def test_empty_and_non_text_values_are_safe(source: str, translated: str) -> None:
    assert not has_excessive_repetition(source, translated)


def test_threefold_expansion_and_repetition_thresholds_are_strict() -> None:
    source = "ん" * 10
    assert not has_excessive_repetition(source, "嗯" * 30)
    assert has_excessive_repetition(source, "嗯" * 31)

    # Six copies are the minimum even when the run is long enough.
    assert not has_excessive_repetition("はい", "好的我知道了" * 5)
    assert has_excessive_repetition("はい", "好的我知道了" * 6)


def test_inputs_are_never_modified() -> None:
    source = " だめ、だめ！ "
    translated = " 不行，" * 80
    assert has_excessive_repetition(source, translated)
    assert source == " だめ、だめ！ "
    assert translated == " 不行，" * 80
