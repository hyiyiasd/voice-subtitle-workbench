from __future__ import annotations

import json
import math
import shutil
import wave
from array import array
from pathlib import Path

import pytest

import voice_subtitle_translator.dubbing as dubbing_module
from voice_subtitle_translator.domain import DubbingSettings, Segment, VoiceRenderRequest
from voice_subtitle_translator.dubbing import (
    DraftNotReadyError,
    DubbingCancelledError,
    DubbingService,
    VoiceModelManager,
)
from voice_subtitle_translator.dubbing_prosody import build_render_units, reference_window
from voice_subtitle_translator.index_tts_runtime import DemucsStemSeparator
from voice_subtitle_translator.paths import AppPaths


def _paths(root: Path) -> AppPaths:
    data = root / "data"
    paths = AppPaths(
        root=root,
        data=data,
        config=data / "config",
        models=data / "models",
        cache=data / "cache",
        logs=data / "logs",
        temp=data / "temp",
        gpu_runtime=data / "gpu-runtime",
    )
    paths.ensure()
    return paths


def _wav(path: Path, duration_ms: int, *, rate: int = 44_100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(b"\0\0" * round(duration_ms * rate / 1000))


def _model(root: Path) -> Path:
    model = root / "IndexTTS-2.5"
    model.mkdir()
    for name in ("config.yaml", "gpt.pth", "s2mel.pth", "codec.pth"):
        (model / name).write_bytes(b"placeholder")
    _wav(model / "参考音频" / "说话-你好，开拓者。.wav", 4_000)
    return model


class FakeSeparator:
    def __init__(self) -> None:
        self.calls = 0

    def separate(self, media, vocals, background, *, should_stop=None) -> None:
        self.calls += 1
        _tone(vocals, 5_000)
        _wav(background, 5_000)


class FakeRenderer:
    def __init__(self, duration_ms: int) -> None:
        self.duration_ms = duration_ms
        self.requests: list[VoiceRenderRequest] = []

    def render(self, request: VoiceRenderRequest) -> None:
        self.requests.append(request)
        _wav(Path(request.output_path), round(self.duration_ms / request.speed_factor))

    def close(self) -> None:
        pass


def _tone(path: Path, duration_ms: int, *, amplitude: int = 1000) -> None:
    _wav(path, duration_ms)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(44_100)
        samples = array("h", (
            round(amplitude * math.sin(2 * math.pi * 220 * index / 44_100))
            for index in range(round(duration_ms * 44_100 / 1000))
        ))
        output.writeframes(samples.tobytes())


def _service(
    tmp_path: Path, *, duration_ms: int
) -> tuple[DubbingService, FakeRenderer, FakeSeparator, Path, Path]:
    paths = _paths(tmp_path)
    model = _model(tmp_path)
    renderer = FakeRenderer(duration_ms)
    separator = FakeSeparator()
    settings = DubbingSettings(
        model_directory=str(model),
        reference_audio_path=str(model / "参考音频" / "说话-你好，开拓者。.wav"),
        use_emotion_references=True,
    )
    service = DubbingService(
        paths,
        settings,
        renderer_factory=lambda: renderer,
        separator=separator,
    )
    service._normalize_render = lambda source, destination: shutil.copy2(  # type: ignore[method-assign]
        source, destination
    )
    service._mix_audio = lambda _background, _voice, destination: _wav(  # type: ignore[method-assign]
        destination, 5_000
    )
    media = tmp_path / "episode.mp4"
    media.write_bytes(b"test-media")
    srt = tmp_path / "episode.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好，开拓者。\n", encoding="utf-8")
    return service, renderer, separator, media, srt


def test_index_model_and_independent_voice_reference(tmp_path: Path) -> None:
    model = _model(tmp_path)
    reference = model / "参考音频" / "说话-你好，开拓者。.wav"
    descriptor = VoiceModelManager.inspect(model, reference_audio=reference)
    assert descriptor.version == "indextts-2.5"
    assert descriptor.reference_audio_path == str(reference.resolve())


def test_short_voice_is_never_slowed_and_cache_is_reused(tmp_path: Path) -> None:
    service, renderer, separator, media, srt = _service(tmp_path, duration_ms=300)
    renderer_factory = service._renderer_factory
    factory_calls = 0

    def counted_factory():
        nonlocal factory_calls
        factory_calls += 1
        return renderer_factory()

    service._renderer_factory = counted_factory
    result = service.generate_draft(media, srt)
    assert [request.speed_factor for request in renderer.requests] == [1.0]
    assert Path(renderer.requests[0].emotion_reference_path).is_file()
    assert renderer.requests[0].emotion_strength == 0.8
    assert result.overflow_segment_ids == ()
    assert separator.calls == 1
    service.generate_draft(media, srt)
    assert separator.calls == 1
    assert len(renderer.requests) == 1
    assert factory_calls == 1


def test_emotion_strength_change_invalidates_draft(tmp_path: Path) -> None:
    service, _renderer, _separator, media, srt = _service(tmp_path, duration_ms=300)
    service.generate_draft(media, srt)
    service.settings.emotion_strength = 0.4
    with pytest.raises(DraftNotReadyError, match="需要更新"):
        service.require_current_draft(media, srt)


def test_disabled_emotion_does_not_pass_original_speaker_reference(tmp_path: Path) -> None:
    service, renderer, _separator, media, srt = _service(tmp_path, duration_ms=300)
    service.settings.use_emotion_references = False
    service.generate_draft(media, srt)
    assert renderer.requests[0].emotion_reference_path == ""


def test_overflow_retries_at_no_more_than_1_2_and_blocks_merge(tmp_path: Path) -> None:
    service, renderer, _separator, media, srt = _service(tmp_path, duration_ms=1_500)
    result = service.generate_draft(media, srt)
    assert [request.speed_factor for request in renderer.requests] == [1.0, 1.2]
    assert len(result.overflow_segment_ids) == 1
    with pytest.raises(DraftNotReadyError, match="译文过长"):
        service.require_current_draft(media, srt)


def test_changed_srt_marks_persistent_draft_stale(tmp_path: Path) -> None:
    service, _renderer, _separator, media, srt = _service(tmp_path, duration_ms=300)
    service.generate_draft(media, srt)
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n字幕已经修改。\n", encoding="utf-8")
    with pytest.raises(DraftNotReadyError, match="需要更新"):
        service.require_current_draft(media, srt)


def test_separator_reuses_complete_temporary_result(tmp_path: Path) -> None:
    separator = DemucsStemSeparator.__new__(DemucsStemSeparator)
    separator.root = tmp_path / "unused-runtime"
    cache = tmp_path / "包含中文" / "cache"
    temporary = cache / ".separating"
    _wav(temporary / "vocals.wav", 1_000)
    _wav(temporary / "background.wav", 1_000)
    media = tmp_path / "包含中文" / "输入.mp4"
    media.parent.mkdir(parents=True, exist_ok=True)
    media.write_bytes(b"media")

    vocals = cache / "vocals.wav"
    background = cache / "background.wav"
    separator.separate(media, vocals, background)

    assert vocals.is_file()
    assert background.is_file()
    assert not temporary.exists()


def test_mix_filter_supports_older_bundled_ffmpeg(tmp_path: Path, monkeypatch) -> None:
    service, _renderer, _separator, _media, _srt = _service(tmp_path, duration_ms=300)
    commands: list[list[str]] = []
    monkeypatch.setattr(dubbing_module, "_run", lambda command: commands.append(command))
    monkeypatch.setattr(service, "_ffmpeg", lambda: Path("ffmpeg.exe"))

    DubbingService._mix_audio(
        service, Path("background.wav"), Path("voice.wav"), Path("mixed.wav")
    )

    filter_value = commands[0][commands[0].index("-filter_complex") + 1]
    assert "normalize=" not in filter_value
    assert "dropout_transition=0" in filter_value


def _phrased_srt(srt: Path) -> None:
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:00,800\n今天\n\n"
        "2\n00:00:00,900 --> 00:00:01,700\n天气不错。\n\n"
        "3\n00:00:02,000 --> 00:00:03,000\n我们出去吧。\n", encoding="utf-8",
    )


def test_coherent_group_renders_once_and_preserves_srt_and_timings(tmp_path: Path) -> None:
    service, renderer, separator, media, srt = _service(tmp_path, duration_ms=500)
    _phrased_srt(srt)
    original = srt.read_bytes()
    service.generate_draft(media, srt)
    manifest = service.require_current_draft(media, srt)
    assert [request.text for request in renderer.requests] == ["今天天气不错。", "我们出去吧。"]
    assert len(manifest.render_groups) == 2
    assert len(manifest.segment_audio) == 3
    assert len(set(manifest.segment_audio.values())) == 2
    assert list(manifest.segment_timings.values()) == [(0, 800), (900, 1700), (2000, 3000)]
    assert separator.calls == 1
    assert srt.read_bytes() == original
    assert all(request.speed_factor == 1 for request in renderer.requests)
    service.generate_draft(media, srt)
    assert len(renderer.requests) == 2


@pytest.mark.parametrize(("left", "right", "gap", "merge"), [
    ("今天", "天气不错。", 100, True),
    ("今天。", "天气不错。", 100, False),
    ("真的吗？", "天气不错。", 0, False),
    ("等一下……", "天气不错。", 0, False),
    ("今天", "天气不错。", 201, False),
    ("今天", "天气不错。", -1, False),
    ("嗯……", "天气不错。", 100, False),
    ("今天", "啊", 100, False),
    ("甲：今天", "天气不错。", 100, False),
    ("今天", "乙：天气不错。", 100, False),
    ("很" * 60, "天气不错。", 100, False),
])
def test_phrasing_has_conservative_boundaries(left, right, gap, merge) -> None:
    cues = [Segment(0, 800, left), Segment(800 + gap, 1800, right)]
    assert len(build_render_units(cues, coherent=True)) == (1 if merge else 2)
    assert len(build_render_units(cues, coherent=False)) == 2


def test_group_size_and_duration_limits() -> None:
    cues = [Segment(index * 900, index * 900 + 800, "今天") for index in range(7)]
    assert [len(unit.cues) for unit in build_render_units(cues, coherent=True)] == [3, 3, 1]
    assert len(build_render_units([Segment(0, 6000, "今天"), Segment(6100, 11000, "很好")],
                                  coherent=True)) == 2


def test_reference_keeps_quiet_audio_and_rejects_silence_or_clicks(tmp_path: Path) -> None:
    vocals = tmp_path / "quiet.wav"
    _tone(vocals, 1200, amplitude=4)
    window, note = reference_window(vocals, 100, 1100)
    assert window == (100, 1100)
    assert note == ""
    _wav(vocals, 1200)
    assert reference_window(vocals, 0, 1200)[0] is None
    _tone(vocals, 120)
    assert reference_window(vocals, 0, 120)[0] is None


def test_reference_never_borrows_neighbour_to_fill_three_seconds(tmp_path: Path) -> None:
    service, renderer, _separator, media, srt = _service(tmp_path, duration_ms=300)
    _phrased_srt(srt)
    service.generate_draft(media, srt)
    # First group ends before the third cue; the independent third reference is ~1s, not 3s.
    assert dubbing_module.wav_duration_ms(Path(renderer.requests[0].emotion_reference_path)) <= 1780
    assert dubbing_module.wav_duration_ms(Path(renderer.requests[1].emotion_reference_path)) <= 1160


def test_group_timeline_does_not_replay_audio_for_each_subtitle(tmp_path: Path) -> None:
    service, renderer, _separator, media, srt = _service(tmp_path, duration_ms=500)
    _phrased_srt(srt)
    original_render = renderer.render

    def render_tone(request):
        original_render(request)
        _tone(Path(request.output_path), 500)

    renderer.render = render_tone
    result = service.generate_draft(media, srt)
    with wave.open(result.voice_timeline_path, "rb") as source:
        source.setpos(round(0.9 * 44100))
        assert set(source.readframes(4410)) == {0}


def test_rerender_only_selected_group_and_reuses_redone_group_after_restart(tmp_path: Path) -> None:
    service, renderer, separator, media, srt = _service(tmp_path, duration_ms=500)
    _phrased_srt(srt)
    service.generate_draft(media, srt)
    before = service.require_current_draft(media, srt)
    ids = list(before.segment_audio)
    untouched = Path(before.segment_audio[ids[2]])
    untouched_mtime = untouched.stat().st_mtime_ns
    service.rerender_segment(media, srt, ids[1])
    after = service.require_current_draft(media, srt)
    assert len(renderer.requests) == 3
    assert renderer.requests[-1].text == "今天天气不错。"
    assert after.segment_audio[ids[0]] == after.segment_audio[ids[1]]
    assert after.segment_audio[ids[0]] != before.segment_audio[ids[0]]
    assert Path(before.segment_audio[ids[0]]).is_file()
    assert untouched.stat().st_mtime_ns == untouched_mtime
    assert separator.calls == 1
    service.generate_draft(media, srt)
    assert len(renderer.requests) == 3


def test_cancelled_redo_retains_previous_complete_draft(tmp_path: Path) -> None:
    service, renderer, _separator, media, srt = _service(tmp_path, duration_ms=500)
    _phrased_srt(srt)
    service.generate_draft(media, srt)
    manifest_path = service.draft_directory(media) / "manifest.json"
    previous = manifest_path.read_bytes()
    segment_id = next(iter(service.require_current_draft(media, srt).segment_audio))
    with pytest.raises(DubbingCancelledError):
        service.rerender_segment(
            media, srt, segment_id, should_stop=lambda: len(renderer.requests) > 2
        )
    assert manifest_path.read_bytes() == previous
    assert service.require_current_draft(media, srt).completed
    assert not list(service.draft_directory(media).rglob("*.candidate.wav"))


def test_paused_groups_resume_without_resynthesis_or_separation(tmp_path: Path) -> None:
    service, renderer, separator, media, srt = _service(tmp_path, duration_ms=500)
    _phrased_srt(srt)
    stop = False

    def progress(stage, done, _total):
        nonlocal stop
        if stage == "正在生成自然语气中文配音" and done == 2:
            stop = True

    with pytest.raises(DubbingCancelledError):
        service.generate_draft(media, srt, on_progress=progress, should_stop=lambda: stop)
    assert len(renderer.requests) == 1
    service.generate_draft(media, srt)
    assert len(renderer.requests) == 2
    assert separator.calls == 1


def test_silent_reference_is_recorded_without_fake_emotion(tmp_path: Path) -> None:
    service, renderer, separator, media, srt = _service(tmp_path, duration_ms=500)

    def silent_separate(_media, vocals, background, **_kwargs):
        separator.calls += 1
        _wav(vocals, 5000)
        _wav(background, 5000)

    separator.separate = silent_separate
    _phrased_srt(srt)
    result = service.generate_draft(media, srt)
    assert result.reference_warning_count == 2
    assert all(request.emotion_reference_path == "" for request in renderer.requests)
    assert len(service.require_current_draft(media, srt).reference_notes) == 2


def test_coherent_setting_invalidates_draft_without_removing_old_wavs(tmp_path: Path) -> None:
    service, renderer, separator, media, srt = _service(tmp_path, duration_ms=500)
    _phrased_srt(srt)
    service.generate_draft(media, srt)
    old_paths = list(service.require_current_draft(media, srt).segment_audio.values())
    service.settings.coherent_phrases = False
    with pytest.raises(DraftNotReadyError, match="需要更新"):
        service.require_current_draft(media, srt)
    service.generate_draft(media, srt)
    assert len(renderer.requests) == 5
    assert all(Path(path).is_file() for path in old_paths)
    assert separator.calls == 1


def test_reference_cache_upgrade_does_not_repeat_separation(tmp_path: Path) -> None:
    service, _renderer, separator, media, srt = _service(tmp_path, duration_ms=500)
    service.generate_draft(media, srt)
    manifest_path = service.cache_directory(media) / "manifest.json"
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    value["version"] = 1
    manifest_path.write_text(json.dumps(value), encoding="utf-8")
    service.generate_draft(media, srt)
    assert separator.calls == 1
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["version"] == 2


def test_emotion_disabled_does_not_warn_for_silent_reference(tmp_path: Path) -> None:
    service, renderer, _separator, media, srt = _service(tmp_path, duration_ms=500)
    service.settings.use_emotion_references = False
    _phrased_srt(srt)
    result = service.generate_draft(media, srt)
    assert result.reference_warning_count == 0
    assert all(request.emotion_reference_path == "" for request in renderer.requests)


def test_redo_gets_fresh_preview_without_deleting_loaded_preview(
    tmp_path: Path, monkeypatch,
) -> None:
    service, _renderer, _separator, media, srt = _service(tmp_path, duration_ms=500)
    _phrased_srt(srt)
    service.generate_draft(media, srt)
    monkeypatch.setattr(
        dubbing_module, "_run", lambda command: Path(command[-1]).write_bytes(b"preview")
    )
    before = service.create_preview(media, srt)
    assert before.is_file()
    cue_id = next(iter(service.require_current_draft(media, srt).segment_audio))
    service.rerender_segment(media, srt, cue_id)
    after = service.create_preview(media, srt)
    assert after != before
    assert before.is_file()
    assert after.is_file()


def test_partial_preview_is_not_reused_after_ffmpeg_failure(tmp_path: Path, monkeypatch) -> None:
    service, _renderer, _separator, media, srt = _service(tmp_path, duration_ms=500)
    service.generate_draft(media, srt)

    def broken(command):
        Path(command[-1]).write_bytes(b"partial")
        raise RuntimeError("ffmpeg failed")

    monkeypatch.setattr(dubbing_module, "_run", broken)
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        service.create_preview(media, srt)
    assert not list(service.draft_directory(media).rglob("*.mkv"))


def test_group_overflow_blocks_merge_and_maximum_speed_is_bounded(tmp_path: Path) -> None:
    service, renderer, _separator, media, srt = _service(tmp_path, duration_ms=4000)
    _phrased_srt(srt)
    service.settings.max_speed_factor = 5.0
    result = service.generate_draft(media, srt)
    assert len(result.overflow_segment_ids) == 3
    assert max(request.speed_factor for request in renderer.requests) == 1.2
    with pytest.raises(DraftNotReadyError, match="译文过长"):
        service.merge(media, srt)
