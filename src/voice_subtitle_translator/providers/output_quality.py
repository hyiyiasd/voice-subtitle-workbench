from __future__ import annotations

import unicodedata
from collections.abc import Iterator


def translation_text_limit(source: str) -> int:
    """Return a generous per-cue character budget, without altering the text."""
    return max(48, min(512, len(source) * 4 + 24))


def _normalise_for_repetition(text: str) -> str:
    # Ignore formatting, punctuation and symbols so that changing separators
    # cannot hide a loop. Keep combining marks only on actual letters/numbers;
    # standalone emoji presentation marks must not become apparent dialogue.
    characters: list[str] = []
    has_text_base = False
    for character in unicodedata.normalize("NFKC", text):
        category = unicodedata.category(character)
        if category.startswith(("L", "N")):
            characters.append(character)
            has_text_base = True
        elif category.startswith("M") and has_text_base and character not in "\ufe0e\ufe0f":
            characters.append(character)
        else:
            has_text_base = False
    return "".join(characters)


def _periodic_runs(text: str) -> Iterator[tuple[int, int]]:
    """Yield (complete copies, repeated characters) for short contiguous loops."""
    for period in range(1, min(16, len(text) // 2) + 1):
        matching_characters = 0
        for index in range(period, len(text)):
            if text[index] == text[index - period]:
                matching_characters += 1
            else:
                if matching_characters >= period:
                    copies = 1 + matching_characters // period
                    yield copies, copies * period
                matching_characters = 0
        if matching_characters >= period:
            copies = 1 + matching_characters // period
            yield copies, copies * period


def has_excessive_repetition(source: str, translated: str) -> bool:
    """Detect clear, amplified generation loops, not normal repeated dialogue.

    This is deliberately conservative. Both the output and a contiguous loop
    within it must exceed three times the source length (with a 24-character
    floor). That loop must contain at least six complete copies, and at least
    three more copies than any short periodic run already in the source.
    Text is only inspected: callers must reject/retry, never trim a result.
    """
    normalised_source = _normalise_for_repetition(source)
    normalised_translation = _normalise_for_repetition(translated)
    if not normalised_source or not normalised_translation:
        return False

    minimum_run_length = max(24, len(normalised_source) * 3)
    if len(normalised_translation) <= minimum_run_length:
        return False

    source_copies = max((copies for copies, _ in _periodic_runs(normalised_source)), default=1)
    minimum_copies = max(6, source_copies + 3)
    return any(
        copies >= minimum_copies and length > minimum_run_length
        for copies, length in _periodic_runs(normalised_translation)
    )
