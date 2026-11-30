import numpy as np
import pytest

from voice_subtitle_translator.qwen3_alignment import (
    align_characters,
    frame_regions,
    refine_cue_boundaries,
    subtitle_cues,
)


def test_frame_regions_follow_payload_order_and_do_not_reinterpret_uncertainty_as_silence():
    # Deliberately not the usual silence/vocalisation/speech order.
    classes = ["speech", "silence", "vocalisation"]
    probabilities = np.array(
        [[0.9, 0.05, 0.05]] * 3
        + [[0.34, 0.33, 0.33]]
        + [[0.9, 0.05, 0.05]] * 2
        + [[0.05, 0.05, 0.9]] * 3
        + [[0.34, 0.33, 0.33]] * 3
        + [[0.05, 0.9, 0.05]] * 3,
    )
    regions = frame_regions(probabilities, classes, frame_ms=40, duration_ms=600)
    assert [(r["label"], r["start_ms"], r["end_ms"]) for r in regions] == [
        ("speech", 0, 240), ("vocalisation", 240, 360), ("silence", 480, 600),
    ]
    assert regions[0]["confidence"] == pytest.approx((5 * 0.9 + 0.34) / 6)
    assert all(0 <= r["start_ms"] < r["end_ms"] <= 600 for r in regions)


def test_frame_regions_never_bridge_a_confident_different_sound_even_if_brief():
    probabilities = [[0.05, 0.05, 0.9]] * 3 + [[0.9, 0.05, 0.05]]
    probabilities += [[0.05, 0.05, 0.9]] * 3
    regions = frame_regions(
        probabilities, ["silence", "vocalisation", "speech"], frame_ms=40, duration_ms=280,
    )
    assert [(r["start_ms"], r["end_ms"]) for r in regions] == [(0, 120), (160, 280)]
    assert [r["label"] for r in regions] == ["speech", "speech"]


def test_frame_regions_keep_only_confident_events_and_clip_to_recording():
    classes = ["silence", "vocalisation", "speech"]
    probabilities = [[0.69, 0.2, 0.11]] * 3 + [[0.1, 0.61, 0.29]] * 4
    regions = frame_regions(probabilities, classes, frame_ms=40, duration_ms=250)
    assert len(regions) == 1
    assert regions[0]["label"] == "vocalisation"
    assert regions[0]["start_ms"] == 120
    assert regions[0]["end_ms"] == 250
    assert frame_regions(
        [[0.34, 0.33, 0.33]] * 10, classes, frame_ms=40, duration_ms=400,
    ) == []
    assert frame_regions(np.empty((0, 3)), classes, frame_ms=40, duration_ms=400) == []
    assert frame_regions([[0.1, 0.8, 0.1]] * 3, classes, frame_ms=40, duration_ms=0) == []


@pytest.mark.parametrize("probabilities, classes, frame_ms", [
    ([[0.1, 0.1, 0.8]], ["silence", "speech", "unknown"], 40),
    ([[0.1, 0.9]], ["silence", "vocalisation", "speech"], 40),
    ([[np.nan, 0.1, 0.9]], ["silence", "vocalisation", "speech"], 40),
    ([[0.1, 0.1, 0.1]], ["silence", "vocalisation", "speech"], 40),
    ([[-0.1, 0.1, 1]], ["silence", "vocalisation", "speech"], 40),
    ([[0.1, 0.1, 0.8]], ["silence", "vocalisation", "speech"], 0),
])
def test_frame_regions_reject_invalid_payload_without_guessing(probabilities, classes, frame_ms):
    with pytest.raises(ValueError):
        frame_regions(probabilities, classes, frame_ms=frame_ms, duration_ms=1000)


def test_refine_cue_boundaries_uses_local_speech_evidence_without_touching_text_or_input():
    cues = [
        {"text": "あ、そう。", "start_ms": 1000, "end_ms": 2000, "id": 7},
        {"text": "はい。", "start_ms": 2200, "end_ms": 3000},
    ]
    regions = [
        {"label": "speech", "start_ms": 900, "end_ms": 2080, "confidence": 0.9},
        {"label": "speech", "start_ms": 2270, "end_ms": 3100, "confidence": 0.8},
    ]
    refined = refine_cue_boundaries(cues, regions, duration_ms=4000)
    assert refined == [
        {"text": "あ、そう。", "start_ms": 900, "end_ms": 2080, "id": 7},
        {"text": "はい。", "start_ms": 2270, "end_ms": 3100},
    ]
    assert cues[0]["start_ms"] == 1000
    assert refined[0] is not cues[0]


def test_refine_cue_boundaries_does_not_jump_to_other_sentence_or_use_vocalisations():
    cues = [{"text": "あ。", "start_ms": 1000, "end_ms": 2000}]
    regions = [
        {"label": "speech", "start_ms": 2000, "end_ms": 2800, "confidence": 0.99},
        {"label": "speech", "start_ms": 700, "end_ms": 2300, "confidence": 0.99},
        {"label": "speech", "start_ms": 950, "end_ms": 2050, "confidence": 0.6},
        {"label": "vocalisation", "start_ms": 900, "end_ms": 2100, "confidence": 0.99},
    ]
    assert refine_cue_boundaries(cues, regions, duration_ms=3000) == cues
    assert refine_cue_boundaries(cues, [], duration_ms=3000) == cues
    assert refine_cue_boundaries([], regions, duration_ms=3000) == []


def test_refine_cue_boundaries_does_not_create_neighbour_overlap():
    cues = [
        {"text": "一", "start_ms": 500, "end_ms": 950},
        {"text": "二", "start_ms": 1000, "end_ms": 2000},
        {"text": "三", "start_ms": 2050, "end_ms": 3000},
    ]
    regions = [{"label": "speech", "start_ms": 900, "end_ms": 2100, "confidence": 0.9}]
    refined = refine_cue_boundaries(cues, regions, duration_ms=3000)
    assert refined[1] == cues[1]
    assert all(first["end_ms"] <= second["start_ms"]
               for first, second in zip(refined, refined[1:], strict=False))


def test_refine_cue_boundaries_does_not_consume_the_same_gap_twice():
    cues = [
        {"text": "一", "start_ms": 1000, "end_ms": 2000},
        {"text": "二", "start_ms": 2200, "end_ms": 3000},
    ]
    regions = [
        {"label": "speech", "start_ms": 1000, "end_ms": 2130, "confidence": 0.9},
        {"label": "speech", "start_ms": 2070, "end_ms": 3000, "confidence": 0.9},
    ]
    refined = refine_cue_boundaries(cues, regions, duration_ms=3000)
    assert refined[0]["end_ms"] == 2130
    assert refined[1]["start_ms"] == 2200
    assert refined[0]["end_ms"] <= refined[1]["start_ms"]


def test_empty_or_invalid_ctc_probabilities_fail_cleanly_and_empty_audio_has_no_cues():
    vocab = {"chars": ["あ"], "blank_index": 0, "acoustic_only": True}
    assert align_characters(np.empty((0, 3)), "。", vocab, frame_ms=40) == []
    for probabilities in [np.empty((0, 3)), np.array([]), np.full((2, 3), np.nan)]:
        with pytest.raises(ValueError):
            align_characters(probabilities, "あ", vocab, frame_ms=40)
    assert subtitle_cues([{"text": "あ", "start_ms": 0, "end_ms": 100}], duration_ms=0) == []
