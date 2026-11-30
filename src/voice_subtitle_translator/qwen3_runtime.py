from __future__ import annotations

import json

from .paths import AppPaths, bundled_resource
from .worker_client import WorkerClient


class Qwen3ASRRuntime:
    def __init__(self, paths: AppPaths) -> None:
        self.paths = paths
        self.root = paths.data / "runtime" / "qwen3-asr"
        self.python = self.root / ".venv" / "Scripts" / "python.exe"

    def is_ready(self) -> bool:
        try:
            status = json.loads((self.root / "deployment.json").read_text(encoding="utf-8"))
            return (self.python.is_file() and isinstance(status, dict)
                    and status.get("engine") == "qwen3-asr-native")
        except (OSError, ValueError):
            return False

    def worker(self) -> WorkerClient:
        if not self.is_ready():
            raise RuntimeError(
                "Qwen3-ASR 独立运行环境尚未安装或验证。请运行 scripts/install_qwen3_asr.ps1，"
                f"环境目录：{self.root}。不需要重新下载模型权重。"
            )
        return WorkerClient(
            cwd=self.paths.root,
            command=[str(self.python), "-X", "utf8", "-u",
                     str(bundled_resource("scripts/qwen3_asr_worker.py"))],
            env_overrides={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                           "PYTHONPATH": "", "PYTHONUTF8": "1"},
            log_name="qwen3-asr.log",
        )
