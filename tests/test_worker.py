from pathlib import Path

import pytest

from voice_subtitle_translator.worker_client import WorkerClient, WorkerCrashedError


def test_worker_uses_request_ids_and_shuts_down(tmp_path: Path) -> None:
    with WorkerClient(cwd=tmp_path) as worker:
        assert worker.call("ping", {"worker": "asr"}) == {"alive": True, "worker": "asr"}
        windows_path = r"F:\节目目录\第一话.mp3"
        assert worker.call("echo", {"path": windows_path}) == {"path": windows_path}


def test_force_stop_closes_worker_and_releases_process(tmp_path: Path):
    with WorkerClient(cwd=tmp_path) as worker:
        assert worker.call("ping")["alive"]
        worker.terminate()
        worker._process.wait(timeout=5)
        with pytest.raises(WorkerCrashedError):
            worker.call("ping")
    assert worker._process.poll() is not None
