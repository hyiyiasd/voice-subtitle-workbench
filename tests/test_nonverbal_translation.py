from __future__ import annotations

import pytest

from voice_subtitle_translator.providers.nonverbal import translate_nonverbal


@pytest.mark.parametrize(
    "source",
    ["...", "…", "……", "❤", "❤️", "❤︎", "！？", "（...）", " ～❤… ", "\n...\t"],
)
def test_punctuation_and_symbols_are_preserved_verbatim(source: str) -> None:
    assert translate_nonverbal(source) == source


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("んんっ、んっ、ん", "嗯嗯、嗯、嗯"),
        ("ンンッ、ンッ、ン", "嗯嗯、嗯、嗯"),
        ("ん", "嗯"),
        ("ん？", "嗯？"),
        ("（んっ…）", "（嗯…）"),
        (" んっ\nンッ❤ ", " 嗯\n嗯❤ "),
    ],
)
def test_humming_only_cues_are_conservatively_transliterated(
    source: str, expected: str
) -> None:
    assert translate_nonverbal(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "", " ", "\t\r\n", "っ", "ッ…", "あ", "あっ", "うん", "んー", "んん、そう？",
        "こんにちは", "んっ、待って", "本当？", "嗯", "123", "１", "ん1", "...2...", "abc",
        "Thank you", "[music]", "（息）", "(breathing)",
    ],
)
def test_words_digits_and_ambiguous_cues_still_require_translation(source: str) -> None:
    assert translate_nonverbal(source) is None


@pytest.mark.parametrize(
    "source",
    [
        "\x00", "\x1c", "\u200b", "\u202e", "\ufeff", "\ufe0f", "\u0301", "...\x00",
        "ん\u200b", "❤\u200d❤", "...\x1c", "ん\ufe0f",
    ],
)
def test_controls_and_unattached_combining_marks_are_not_bypassed(source: str) -> None:
    assert translate_nonverbal(source) is None
