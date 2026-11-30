from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_vad_models_transcription import _paths, _write_silence

from voice_subtitle_translator.domain import ProjectSettings
from voice_subtitle_translator.project import Project
from voice_subtitle_translator.transcription import (
    TranscriptionCancelledError,
    TranscriptionService,
)


@pytest.mark.parametrize("failure_mode", ["worker_error", "force_stop"])
def test_qwen_failed_or_cancelled_second_batch_preserves_completed_alignment(
    tmp_path: Path, monkeypatch, failure_mode: str,
) -> None:
    """Only completed batches survive; starting again is not assumed to skip ASR."""
    paths = _paths(tmp_path / "portable")
    project_path = tmp_path / "sample.vstproj"
    media = tmp_path / "sample.media"
    media.write_bytes(b"user-owned original media")
    stop_requested = False
    workers = []
    chunk_paths = []
    worker_changes = []
    frame_events = [
        {"label": "speech", "start_ms": 200, "end_ms": 700, "confidence": 0.95},
        {"label": "vocalisation", "start_ms": 720, "end_ms": 780, "confidence": 0.9},
    ]

    class FakeManager:
        def verify(self, model_id: str) -> None:
            assert model_id in {"silero-vad-v6", "qwen3-asr-ja-anime"}

        def model_path(self, model_id: str) -> Path:
            return paths.models / model_id

    class FakeWorker:
        def __init__(self, *, cwd: Path) -> None:
            assert cwd == paths.root
            self.index = len(workers)
            self.calls = 0
            self.exited = False
            workers.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            self.exited = True

        def call(self, method: str, params: dict) -> dict:
            nonlocal stop_requested
            self.calls += 1
            if self.index == 0:
                assert method == "vad.detect"
                return {"ranges": [
                    {"start_ms": 100, "end_ms": 800},
                    {"start_ms": 1800, "end_ms": 2500},
                ]}
            assert method == "asr.transcribe"
            assert params["provider"] == "qwen3-asr"
            chunk = params["chunk"]
            path = Path(chunk["path"])
            chunk_paths.append(path)
            assert path.is_file()
            if self.calls == 2:
                if failure_mode == "worker_error":
                    raise RuntimeError("second batch failed")
                # Force pause may race with an IPC result. The returned result
                # must not overwrite the previously persisted complete batch.
                stop_requested = True
            return {
                "candidates": [{
                    "start_ms": chunk["start_ms"], "end_ms": chunk["end_ms"],
                    "text": "テスト" if self.calls == 1 else "未保存",
                    "language": "ja", "confidence": None,
                }],
                "alignment": "ctc-frame",
                "frame_events": frame_events,
                "warnings": ["first batch recovered by splitting"],
                "split_retries": 1,
            }

    def fake_normalize(_ffmpeg: Path, source: Path, destination: Path) -> None:
        assert source == media
        _write_silence(destination, duration_ms=3000)

    monkeypatch.setattr("voice_subtitle_translator.transcription.normalize_audio", fake_normalize)
    monkeypatch.setattr("voice_subtitle_translator.transcription.WorkerClient", FakeWorker)
    monkeypatch.setattr(
        "voice_subtitle_translator.transcription.Qwen3ASRRuntime.is_ready", lambda self: True,
    )
    monkeypatch.setattr(
        "voice_subtitle_translator.transcription.Qwen3ASRRuntime.worker",
        lambda self: FakeWorker(cwd=paths.root),
    )

    expected_error = RuntimeError if failure_mode == "worker_error" else TranscriptionCancelledError
    with Project.create(project_path, ProjectSettings()) as project:
        project.set_media(media)
        service = TranscriptionService(
            project, paths=paths, model_manager=FakeManager(),
            ffmpeg_path=tmp_path / "ffmpeg.exe",
        )
        with pytest.raises(expected_error):
            service.run(
                model_id="qwen3-asr-ja-anime",
                should_stop=lambda: stop_requested,
                on_worker_change=worker_changes.append,
            )

    # Reopening proves the earlier subtitle and event metadata were committed,
    # rather than only retained in the service's in-memory objects.
    with Project.open(project_path) as project:
        segments = project.list_segments()
        assert [(row.start_ms, row.end_ms, row.source_text) for row in segments] == [
            (100, 800, "テスト"),
        ]
        tasks = project.connection.execute("SELECT id FROM tasks").fetchall()
        assert len(tasks) == 1
        task = project.task(tasks[0][0])
        assert task["status"] == ("failed" if failure_mode == "worker_error" else "interrupted")
        assert task["total_batches"] == 2
        assert task["completed_batches"] == 1
        batches = project.connection.execute(
            "SELECT batch_index, result_json FROM task_batches WHERE task_id=?", (task["id"],),
        ).fetchall()
        assert len(batches) == 1
        assert batches[0]["batch_index"] == 0
        result = json.loads(batches[0]["result_json"])
        assert result["segment_ids"] == [segments[0].id]
        assert result["alignment"] == "ctc-frame"
        assert result["alignment_version"] == 2
        assert result["frame_events"] == frame_events
        assert result["split_retries"] == 1
        assert result["warnings"] == ["first batch recovered by splitting"]

    assert len(workers) == 2
    assert [worker.calls for worker in workers] == [1, 2]
    assert all(worker.exited for worker in workers)
    assert worker_changes == [workers[0], None, workers[1], None]
    assert len(chunk_paths) == 2
    assert all(not path.exists() for path in chunk_paths)
    assert not list(paths.temp.glob("*.wav"))
    assert media.read_bytes() == b"user-owned original media"
