from __future__ import annotations

import os
import secrets
import shutil
import socket
import subprocess
import time
from pathlib import Path
from threading import Event, Lock

import httpx

from .domain import VoiceRenderRequest
from .paths import bundled_resource


class VoiceRuntimeManager:
    """Locate an isolated IndexTTS runtime without importing torch into the GUI."""

    @staticmethod
    def locate_root(directory: str | Path) -> Path | None:
        if not str(directory).strip():
            return None
        root = Path(directory).resolve()
        if (
            (root / "indextts" / "infer_v2_5.py").is_file()
            and (root / ".venv" / "Scripts" / "python.exe").is_file()
        ):
            return root
        return None

    @classmethod
    def validate(cls, directory: str | Path) -> tuple[bool, str]:
        root = cls.locate_root(directory)
        if root is None:
            return False, "未找到 IndexTTS-2.5 源码与独立 Python 环境。"
        if not (root / "deployment.json").is_file():
            return False, "IndexTTS 环境尚未完成安装校验，请运行安装脚本。"
        return True, str(root)


class IndexTTSClient:
    def __init__(
        self,
        runtime_directory: str | Path,
        *,
        model_directory: str | Path,
        logs_directory: Path,
    ) -> None:
        root = VoiceRuntimeManager.locate_root(runtime_directory)
        if root is None:
            raise FileNotFoundError("IndexTTS-2.5 运行目录无效。")
        self.root = root
        self.model_directory = Path(model_directory).resolve()
        self.logs_directory = logs_directory
        self._stop = Event()
        self._lock = Lock()
        self._process: subprocess.Popen | None = None
        self._client: httpx.Client | None = None
        self._log = None
        self._token = secrets.token_urlsafe(32)

    def _start(self) -> None:
        if self._stop.is_set():
            raise RuntimeError("配音已取消。")
        if self._client is not None:
            return
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.logs_directory.mkdir(parents=True, exist_ok=True)
        log_path = self.logs_directory / "index-tts.log"
        environment = os.environ.copy()
        environment.update(
            PYTHONUTF8="1",
            PYTHONIOENCODING="utf-8",
            VST_INDEX_API_TOKEN=self._token,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_CACHE=str(self.model_directory / "hf_cache"),
        )
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("配音已取消。")
            self._log = log_path.open("wb")
            self._process = subprocess.Popen(
                [
                    str(self.root / ".venv" / "Scripts" / "python.exe"),
                    "-X", "utf8",
                    str(bundled_resource("scripts/index_tts_bridge.py")),
                    "serve",
                    "--runtime-root", str(self.root),
                    "--model-dir", str(self.model_directory),
                    "--port", str(port),
                ],
                cwd=self.root,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            process = self._process
            self._client = httpx.Client(
                base_url=f"http://127.0.0.1:{port}",
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=httpx.Timeout(600, connect=2),
                trust_env=False,
            )
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline and not self._stop.is_set():
            if process.poll() is not None:
                detail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
                self.close()
                raise RuntimeError(f"IndexTTS 启动失败：\n{detail}\n\n日志：{log_path}")
            try:
                response = self._client.get("/health", timeout=2)
                if response.status_code == 200:
                    return
            except (httpx.HTTPError, AttributeError):
                pass
            self._stop.wait(0.5)
        self.close()
        raise RuntimeError(f"IndexTTS 加载已取消或超时。日志：{log_path}")

    def render(self, request: VoiceRenderRequest) -> None:
        self._start()
        if self._stop.is_set() or self._client is None:
            raise RuntimeError("配音已取消。")
        response = self._client.post(
            "/render",
            json={
                "text": request.text,
                "reference_audio": request.reference_audio_path,
                "emotion_audio": request.emotion_reference_path,
                "emotion_strength": request.emotion_strength,
                # IndexTTS duration_factor > 1 slows down; our public speed > 1 accelerates.
                "duration_factor": 1.0 / request.speed_factor,
            },
        )
        if response.status_code != 200:
            raise RuntimeError(f"IndexTTS 配音失败：{response.text[:2500]}")
        if len(response.content) <= 44 or not response.content.startswith(b"RIFF"):
            raise RuntimeError("IndexTTS 没有返回有效的 WAV 音频。")
        output = Path(request.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(response.content)

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            process, client, log = self._process, self._client, self._log
            self._process = self._client = self._log = None
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        if client:
            client.close()
        if log:
            log.close()


class DemucsStemSeparator:
    def __init__(self, runtime_directory: str | Path, *, ffmpeg: Path, model_cache: Path):
        root = VoiceRuntimeManager.locate_root(runtime_directory)
        if root is None:
            raise FileNotFoundError("IndexTTS 运行环境无效，无法分离背景声。")
        self.root = root
        self.ffmpeg = ffmpeg
        self.model_cache = model_cache

    def separate(self, media, vocals, background, *, should_stop=None) -> None:
        from .dubbing import DubbingCancelledError

        output_root = vocals.parent / ".separating"
        output_root.mkdir(parents=True, exist_ok=True)
        separated = [output_root / "vocals.wav", output_root / "background.wav"]
        if not all(path.is_file() and path.stat().st_size > 44 for path in separated):
            environment = os.environ.copy()
            environment.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
            log_path = output_root / "separation.log"
            with log_path.open("wb") as log:
                process = subprocess.Popen(
                    [
                        str(self.root / ".venv" / "Scripts" / "python.exe"),
                        "-X", "utf8",
                        str(bundled_resource("scripts/index_tts_bridge.py")),
                        "separate", "--input", str(media.resolve()),
                        "--output", str(output_root.resolve()),
                        "--ffmpeg", str(self.ffmpeg),
                        "--model-cache", str(self.model_cache),
                    ],
                    cwd=self.root, env=environment, stdout=log, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                while process.poll() is None:
                    if should_stop and should_stop():
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=3)
                        raise DubbingCancelledError("背景分离已暂停。")
                    time.sleep(0.2)
            if process.returncode:
                detail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
                raise RuntimeError(f"背景分离失败：{detail}")
        if not all(path.is_file() and path.stat().st_size > 44 for path in separated):
            raise RuntimeError("背景分离未生成完整音轨。")
        shutil.copy2(separated[0], vocals)
        shutil.copy2(separated[1], background)
        shutil.rmtree(output_root)
