from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Event, Lock
from urllib.parse import urlsplit

import httpx


class LocalTranslationRuntimeError(RuntimeError):
    """A local llama.cpp startup error that is safe to show in the GUI."""


class LocalLlamaServer:
    """Own a loopback-only llama.cpp server used by the local GGUF provider."""

    def __init__(self, runtime_directory: Path, log_directory: Path) -> None:
        self.runtime_directory = runtime_directory.resolve()
        self.log_directory = log_directory.resolve()
        self._lock = Lock()
        self._process: subprocess.Popen | None = None
        self._log_stream = None
        self._model_path: Path | None = None

    def find_executable(self) -> Path | None:
        names = ("llama-server.exe",) if sys.platform == "win32" else ("llama-server",)
        for name in names:
            direct = self.runtime_directory / name
            if direct.is_file():
                return direct
            matches = sorted(self.runtime_directory.rglob(name))
            if matches:
                return matches[0]
        return None

    def start(
        self,
        model_path: Path,
        base_url: str,
        *,
        cancel_event: Event | None = None,
        timeout_seconds: float = 300.0,
    ) -> None:
        model_path = model_path.resolve()
        if not model_path.is_file() or model_path.suffix.lower() != ".gguf":
            raise LocalTranslationRuntimeError(f"本地 GGUF 模型不存在：{model_path}")
        host, port, health_url = _loopback_endpoint(base_url)

        with self._lock:
            process = self._process
            same_model = self._model_path == model_path
        if process is not None and process.poll() is None and same_model:
            if self._wait_until_healthy(health_url, process, cancel_event, timeout_seconds=2):
                return
        elif process is not None:
            self.stop()

        # Allow a manually started, healthy llama.cpp server to be reused.
        if _health_status(health_url) == 200:
            return

        executable = self.find_executable()
        if executable is None:
            raise LocalTranslationRuntimeError(
                "尚未安装本地 GGUF 推理组件（llama-server.exe）。\n\n"
                f"请把 llama.cpp Windows CUDA 运行包解压到：\n{self.runtime_directory}"
            )
        self.log_directory.mkdir(parents=True, exist_ok=True)
        log_path = self.log_directory / "llama-server.log"
        log_stream = log_path.open("w", encoding="utf-8", errors="replace")
        command = self.build_command(executable, model_path, host=host, port=port)
        creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            process = subprocess.Popen(
                command,
                cwd=executable.parent,
                stdin=subprocess.DEVNULL,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                creationflags=creation_flags,
                env=os.environ.copy(),
            )
        except OSError as exc:
            log_stream.close()
            raise LocalTranslationRuntimeError(
                f"无法启动本地翻译服务：{exc}\n\n运行目录：{executable.parent}"
            ) from exc
        with self._lock:
            self._process = process
            self._log_stream = log_stream
            self._model_path = model_path

        if not self._wait_until_healthy(
            health_url,
            process,
            cancel_event,
            timeout_seconds=timeout_seconds,
        ):
            exit_code = process.poll()
            tail = _read_log_tail(log_path)
            self.stop()
            if cancel_event and cancel_event.is_set():
                raise LocalTranslationRuntimeError("本地模型加载已取消。")
            if exit_code is None:
                reason = f"本地模型在 {timeout_seconds:g} 秒内没有加载完成。"
            else:
                reason = f"本地翻译服务启动失败（退出码 {exit_code}）。"
            detail = f"\n\n运行日志末尾：\n{tail}" if tail else ""
            raise LocalTranslationRuntimeError(
                f"{reason}{detail}\n\n完整日志：{log_path}"
            )

    @staticmethod
    def build_command(
        executable: Path,
        model_path: Path,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> list[str]:
        return [
            str(executable),
            "--model",
            str(model_path),
            "--host",
            host,
            "--port",
            str(port),
            "--ctx-size",
            "2048",
            "--parallel",
            "1",
            "--n-gpu-layers",
            "999",
            "--alias",
            model_path.stem,
        ]

    def _wait_until_healthy(
        self,
        health_url: str,
        process: subprocess.Popen,
        cancel_event: Event | None,
        *,
        timeout_seconds: float,
    ) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if cancel_event and cancel_event.is_set():
                return False
            if process.poll() is not None:
                return False
            status = _health_status(health_url)
            if status == 200:
                return True
            time.sleep(0.25 if timeout_seconds <= 2 else 1.0)
        return False

    def stop(self) -> None:
        with self._lock:
            process = self._process
            log_stream = self._log_stream
            self._process = None
            self._log_stream = None
            self._model_path = None
        if process is not None and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=8)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    process.kill()
                    process.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        if log_stream is not None:
            try:
                log_stream.close()
            except OSError:
                pass


def _loopback_endpoint(base_url: str) -> tuple[str, int, str]:
    parsed = urlsplit(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "http" or host not in {"127.0.0.1", "localhost", "::1"}:
        raise LocalTranslationRuntimeError(
            "本地 GGUF 服务只能绑定 http://127.0.0.1，当前 Base URL 不安全。"
        )
    port = parsed.port or 8080
    launch_host = "127.0.0.1" if host == "localhost" else host
    return launch_host, port, f"http://127.0.0.1:{port}/health"


def _health_status(url: str) -> int | None:
    try:
        response = httpx.get(url, timeout=1.0, trust_env=False)
        return response.status_code
    except httpx.HTTPError:
        return None


def _read_log_tail(path: Path, *, limit: int = 6000) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:].strip()
