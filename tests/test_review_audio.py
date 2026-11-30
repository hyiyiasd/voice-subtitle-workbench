from __future__ import annotations

import wave
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from voice_subtitle_translator import review_audio
from voice_subtitle_translator.domain import ASRCandidate, ModelDescriptor
from voice_subtitle_translator.paths import AppPaths
from voice_subtitle_translator.transcription import TranscriptionCancelledError


class FakeManager:
    def __init__(self, root):
        self.root = root
        self.verified = []
        entries = {
            "anime": ("ctranslate2", ("ja",)),
            "qwen": ("transformers-qwen3-asr", ("ja",)),
            "reazonspeech-k2-ja": ("sherpa-onnx", ("ja",)),
            "english": ("ctranslate2", ("en",)),
            "missing": ("ctranslate2", ("multilingual",)),
            "translation": ("ctranslate2", ("ja",)),
        }
        self.models = {
            identity: SimpleNamespace(descriptor=ModelDescriptor(
                identity, identity, "test", "1", "test", "", 0, languages, 0, runtime,
            )) for identity, (runtime, languages) in entries.items()
        }

    def is_runnable_asr(self, model_id):
        return model_id != "translation"

    def is_installed(self, model_id):
        return model_id != "missing"

    def model_path(self, model_id):
        return self.root / model_id

    def verify(self, model_id):
        self.verified.append(model_id)


def write_wav(path, seconds):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(b"\x11\x01" * (seconds * 16_000))


@pytest.fixture
def app(tmp_path, monkeypatch):
    paths = AppPaths(tmp_path, tmp_path / "data", tmp_path / "config", tmp_path / "models",
                     tmp_path / "cache", tmp_path / "logs", tmp_path / "temp", tmp_path / "gpu")
    source = tmp_path / "原音.wav"
    write_wav(source, 8)
    manager = FakeManager(paths.models)
    monkeypatch.setattr(review_audio.Qwen3ASRRuntime, "is_ready", lambda _: False)
    service = review_audio.AudioReviewService(
        paths=paths, model_manager=manager, ffmpeg_path=tmp_path / "ffmpeg.exe",
    )
    return service, source


def candidate(start, end, text):
    return asdict(ASRCandidate(start, end, text, "ja"))


def fake_worker(monkeypatch, responses):
    calls = []

    class Worker:
        closed = False

        def call(self, name, params):
            assert name == "asr.transcribe"
            chunk = params["chunk"]
            assert review_audio.wav_duration_ms(Path(chunk["path"])) == (
                chunk["end_ms"] - chunk["start_ms"]
            )
            calls.append(params)
            result = responses.pop(0)
            if isinstance(result, Exception):
                raise result
            return result

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.closed = True

    worker = Worker()
    monkeypatch.setattr(review_audio, "WorkerClient", lambda **_: worker)
    return worker, calls


def test_review_model_options_hide_non_asr_missing_and_unready(app):
    service, _ = app
    options = review_audio.available_review_models(
        service.paths, service.model_manager, exclude_model_id="reazonspeech-k2-ja",
    )
    assert [option.id for option in options] == ["anime"]


def test_padded_review_filters_neighbors_and_writes_only_temporary_wav(app, monkeypatch):
    service, source = app
    original = source.read_bytes()
    worker, calls = fake_worker(monkeypatch, [{"candidates": [
        candidate(1_000, 1_950, "前の行。"), candidate(2_100, 3_650, "対象の行。"),
        candidate(4_050, 4_950, "次の行。"),
    ]}])
    lifecycle = []
    result = service.run(source, 2_000, 4_000, model_id="anime", on_worker_change=lifecycle.append)
    assert result == ASRCandidate(2_100, 3_650, "対象の行。", "ja")
    assert len(calls) == 1
    assert (calls[0]["chunk"]["start_ms"], calls[0]["chunk"]["end_ms"]) == (1_000, 5_000)
    assert calls[0]["chunk"]["language_hint"] == calls[0]["language"] == "ja"
    assert service.model_manager.verified == ["anime"]
    assert lifecycle == [worker, None] and worker.closed
    assert not Path(calls[0]["chunk"]["path"]).exists()
    assert list(service.paths.temp.iterdir()) == []
    assert not service.paths.cache.exists()
    assert source.read_bytes() == original


@pytest.mark.parametrize("first_pass", [
    [candidate(1_000, 1_990, "前の行。"), candidate(4_010, 4_940, "次の行。")],
    [candidate(1_000, 5_000, "前の行。対象の行。次の行。")],
    [candidate(2_010, 2_500, "対象の"), candidate(3_000, 4_000, "行。")],
])
def test_padded_ambiguity_retries_exact_audio_in_same_worker(app, monkeypatch, first_pass):
    service, source = app
    worker, calls = fake_worker(monkeypatch, [
        {"candidates": first_pass}, {"candidates": [candidate(2_050, 3_800, "対象の行。")]},
    ])
    assert service.run(source, 2_000, 4_000, model_id="anime").text == "対象の行。"
    assert len(calls) == 2 and worker.closed
    assert (calls[1]["chunk"]["start_ms"], calls[1]["chunk"]["end_ms"]) == (2_000, 4_000)


def test_no_target_result_returns_none_rather_than_context(app, monkeypatch):
    service, source = app
    _, calls = fake_worker(monkeypatch, [
        {"candidates": [candidate(4_000, 4_990, "次の行。")]}, {"candidates": []},
    ])
    assert service.run(source, 2_000, 4_000, model_id="anime") is None
    assert len(calls) == 2


def test_reazon_without_timed_sentences_only_receives_exact_target(app, monkeypatch):
    service, source = app
    _, calls = fake_worker(monkeypatch, [{"candidates": [candidate(2_000, 4_000, "対象の行。")]}])
    result = service.run(source, 2_000, 4_000, model_id="reazonspeech-k2-ja", device="cuda")
    assert result.text == "対象の行。"
    assert len(calls) == 1
    assert calls[0]["provider"] == "reazonspeech-k2"
    assert calls[0]["device"] == "cpu"
    assert (calls[0]["chunk"]["start_ms"], calls[0]["chunk"]["end_ms"]) == (2_000, 4_000)


def test_qwen_ignores_padded_alignment_fallback(app, monkeypatch):
    service, source = app
    worker, calls = fake_worker(monkeypatch, [
        {"alignment": "segment-fallback", "candidates": [candidate(2_030, 3_800, "混入した文。") ]},
        {"alignment": "ctc-frame", "candidates": [candidate(2_030, 3_800, "対象の行。") ]},
    ])
    monkeypatch.setattr(review_audio.Qwen3ASRRuntime, "is_ready", lambda _: True)
    monkeypatch.setattr(review_audio.Qwen3ASRRuntime, "worker", lambda _: worker)
    result = service.run(source, 2_000, 4_000, model_id="qwen", device="cuda")
    assert result.text == "対象の行。"
    assert len(calls) == 2 and worker.closed
    assert calls[0]["compute_type"] == "bfloat16"


def test_normalized_cache_is_reused_and_not_modified(app, monkeypatch):
    service, _ = app
    source = service.paths.root / "原音.mkv"
    source.write_bytes(b"synthetic media")
    cache = service.paths.cache / "audio" / (review_audio.quick_file_fingerprint(source) + ".wav")
    write_wav(cache, 8)
    before = cache.read_bytes()
    monkeypatch.setattr(
        review_audio.subprocess, "run", lambda *a, **k: pytest.fail("cache skipped"),
    )
    fake_worker(monkeypatch, [{"candidates": [candidate(2_000, 4_000, "対象の行。")]}])
    assert service.run(source, 2_000, 4_000, model_id="anime").text == "対象の行。"
    assert cache.read_bytes() == before


def test_original_media_is_only_decoded_for_bounded_clip(app, monkeypatch):
    service, _ = app
    source = service.paths.root / "元音源.mp4"
    source.write_bytes(b"synthetic media")
    service.ffmpeg_path.write_bytes(b"synthetic ffmpeg")
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        write_wav(Path(command[-1]), 4)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(review_audio.subprocess, "run", fake_run)
    fake_worker(monkeypatch, [{"candidates": [candidate(2_000, 4_000, "対象の行。")]}])
    assert service.run(source, 2_000, 4_000, model_id="anime").text == "対象の行。"
    command, = commands
    assert command[command.index("-ss") + 1] == "1.000"
    assert command[command.index("-t") + 1] == "4.000"
    assert command[command.index("-i") + 1] == str(source)
    assert not Path(command[-1]).exists()


def test_bundled_pyav_fallback_extracts_normalized_window(app, monkeypatch):
    service, _ = app
    source = service.paths.root / "48k-音源.wav"
    with wave.open(str(source), "wb") as writer:
        writer.setparams((2, 2, 48_000, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x11\x01\x10\x01" * (48_000 * 8))
    monkeypatch.setattr(review_audio.shutil, "which", lambda _: None)
    _, calls = fake_worker(monkeypatch, [{"candidates": [candidate(2_000, 4_000, "対象の行。")]}])
    assert service.run(source, 2_000, 4_000, model_id="anime").text == "対象の行。"
    assert calls[0]["chunk"]["end_ms"] == 5_000
    assert not Path(calls[0]["chunk"]["path"]).exists()


def test_worker_error_cleans_temporary_clip(app, monkeypatch):
    service, source = app
    worker, calls = fake_worker(monkeypatch, [RuntimeError("测试故障")])
    with pytest.raises(RuntimeError, match="测试故障"):
        service.run(source, 2_000, 4_000, model_id="anime")
    assert worker.closed and not Path(calls[0]["chunk"]["path"]).exists()


def test_cancelled_review_does_not_launch_worker(app, monkeypatch):
    service, source = app
    _, calls = fake_worker(monkeypatch, [])
    with pytest.raises(TranscriptionCancelledError):
        service.run(source, 2_000, 4_000, model_id="anime", should_stop=lambda: True)
    assert not calls
    assert not service.model_manager.verified
