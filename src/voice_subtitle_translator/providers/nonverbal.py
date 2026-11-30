from __future__ import annotations

import unicodedata


def translate_nonverbal(source_text: str) -> str | None:
    """Preserve punctuation or transliterate an unambiguous humming-only cue.

    This deliberately is not a general vocalisation detector: ordinary kana,
    words and digits must still go through the translation model. No text is
    inferred from the audio or added to the subtitle here.
    """
    if not source_text or not source_text.strip():
        return None

    has_humming = False
    has_short_stop = False
    previous_is_symbol = False
    for character in source_text:
        if character in "んン":
            has_humming = True
            previous_is_symbol = False
            continue
        if character in "っッ":
            has_short_stop = True
            previous_is_symbol = False
            continue
        category = unicodedata.category(character)
        if category.startswith(("P", "S")):
            previous_is_symbol = category.startswith("S")
            continue
        if character in "\t\r\n" or category.startswith("Z"):
            previous_is_symbol = False
            continue
        # Preserve text/emoji presentation on an actual symbol such as a heart,
        # but do not accept hidden controls or standalone combining marks.
        if character in "\ufe0e\ufe0f" and previous_is_symbol:
            previous_is_symbol = False
            continue
        return None

    if has_humming:
        mapping = str.maketrans({"ん": "嗯", "ン": "嗯", "っ": None, "ッ": None})
        return source_text.translate(mapping)
    if has_short_stop:
        # A small tsu alone is not enough evidence to invent a vocalisation.
        return None
    return source_text
