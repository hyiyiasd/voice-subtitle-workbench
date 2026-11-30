from pathlib import Path

import pytest

from voice_subtitle_translator.local_translation import (
    LocalLlamaServer,
    LocalTranslationRuntimeError,
    _loopback_endpoint,
)


def test_local_server_finds_nested_windows_executable(tmp_path: Path) -> None:
    executable = tmp_path / "bin" / "llama-server.exe"
    executable.parent.mkdir()
    executable.write_bytes(b"placeholder")

    server = LocalLlamaServer(tmp_path, tmp_path / "logs")

    assert server.find_executable() == executable


def test_local_server_command_is_loopback_cuda_and_small_context(tmp_path: Path) -> None:
    executable = tmp_path / "llama-server.exe"
    model = tmp_path / "Sakura 14B.gguf"

    command = LocalLlamaServer.build_command(executable, model)

    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--ctx-size") + 1] == "2048"
    assert command[command.index("--n-gpu-layers") + 1] == "999"
    assert command[command.index("--model") + 1] == str(model)


def test_local_server_rejects_non_loopback_base_url() -> None:
    with pytest.raises(LocalTranslationRuntimeError, match="只能绑定"):
        _loopback_endpoint("http://0.0.0.0:8080/v1")


def test_local_server_reports_missing_runtime(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"placeholder")
    server = LocalLlamaServer(tmp_path / "runtime", tmp_path / "logs")
    monkeypatch.setattr(
        "voice_subtitle_translator.local_translation._health_status", lambda _url: None
    )

    with pytest.raises(LocalTranslationRuntimeError, match="llama-server.exe"):
        server.start(model, "http://127.0.0.1:8080/v1")
