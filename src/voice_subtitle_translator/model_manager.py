from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from .domain import ModelDescriptor
from .paths import AppPaths


class ModelIntegrityError(RuntimeError):
    pass


class ModelUnavailableError(RuntimeError):
    pass


class _IncompleteDownloadError(RuntimeError):
    pass


class _RawLfsPointerError(RuntimeError):
    pass


_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    url: str
    relative_path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class ManagedModel:
    descriptor: ModelDescriptor
    artifacts: tuple[ModelArtifact, ...]
    downloadable: bool
    download_mirrors: tuple[str, ...] = ()
    recommendation: str = ""
    description: str = ""
    note: str = ""
    task_type: str = "asr"
    storage_directory: str = ""


class ModelManager:
    def __init__(self, paths: AppPaths, manifest_path: Path) -> None:
        self.paths = paths
        self.manifest_path = manifest_path
        self.models = self._load_manifest(manifest_path)

    @staticmethod
    def _load_manifest(path: Path) -> dict[str, ManagedModel]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        result = {}
        for value in payload["models"]:
            download_mirrors = tuple(value.get("download_mirrors", []))
            if any(not mirror.startswith("https://") for mirror in download_mirrors):
                raise ValueError("模型下载镜像必须使用 HTTPS。")
            descriptor = ModelDescriptor(
                id=value["id"],
                display_name=value["display_name"],
                source=value["source"],
                version=value["version"],
                license=value["license"],
                sha256=value.get("sha256", ""),
                size_bytes=value["size_bytes"],
                languages=tuple(value["languages"]),
                recommended_vram_mb=value["recommended_vram_mb"],
                runtime=value["runtime"],
            )
            artifacts = tuple(ModelArtifact(**artifact) for artifact in value.get("artifacts", []))
            result[descriptor.id] = ManagedModel(
                descriptor=descriptor,
                artifacts=artifacts,
                downloadable=bool(value.get("downloadable", False)),
                download_mirrors=download_mirrors,
                recommendation=value.get("recommendation", ""),
                description=value.get("description", ""),
                note=value.get("note", ""),
                task_type=value.get("task_type", "asr"),
                storage_directory=value.get("storage_directory", ""),
            )
        return result

    def model_path(self, model_id: str) -> Path:
        if model_id not in self.models:
            raise KeyError(model_id)
        model = self.models[model_id]
        return _safe_child(self.paths.models, model.storage_directory or model_id)

    def is_runnable_asr(self, model_id: str) -> bool:
        model = self.models[model_id]
        return (
            model_id != "silero-vad-v6"
            and model.task_type == "asr"
            and model.descriptor.runtime in {"sherpa-onnx", "ctranslate2", "transformers-qwen3-asr"}
            and bool(model.artifacts)
        )

    def translation_model_path(self, model_id: str) -> Path | None:
        model = self.models[model_id]
        if model.task_type != "translation":
            return None
        artifact = next(
            (item for item in model.artifacts if item.relative_path.endswith(".gguf")), None
        )
        return _safe_child(self.model_path(model_id), artifact.relative_path) if artifact else None

    def is_installed(self, model_id: str) -> bool:
        model = self.models[model_id]
        root = self.model_path(model_id)
        return bool(model.artifacts) and all(
            (root / artifact.relative_path).is_file() for artifact in model.artifacts
        )

    def verify(self, model_id: str) -> None:
        model = self.models[model_id]
        root = self.model_path(model_id)
        if not model.artifacts:
            raise ModelUnavailableError(model.note or "模型清单尚未提供可下载文件。")
        for artifact in model.artifacts:
            target = _safe_child(root, artifact.relative_path)
            if not target.is_file() or target.stat().st_size != artifact.size_bytes:
                raise ModelIntegrityError(f"模型文件缺失或大小不符：{target.name}")
            if file_sha256(target) != artifact.sha256.lower():
                raise ModelIntegrityError(f"模型文件 SHA-256 不匹配：{target.name}")

    def download(
        self,
        model_id: str,
        *,
        offline: bool = False,
        on_progress: Callable[[int, int], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        model = self.models[model_id]
        if offline:
            raise ModelUnavailableError("离线模式禁止下载模型。")
        if not model.downloadable or not model.artifacts:
            raise ModelUnavailableError(model.note or "此模型暂未开放自动下载。")
        root = self.model_path(model_id)
        root.mkdir(parents=True, exist_ok=True)
        required_bytes = sum(
            artifact.size_bytes for artifact in model.artifacts
            if not (root / artifact.relative_path).is_file()
        )
        if shutil.disk_usage(root).free < required_bytes + 64 * 1024 * 1024:
            raise ModelUnavailableError("模型目录所在磁盘空间不足，请先释放空间后再下载。")
        completed_bytes = 0
        total_bytes = sum(artifact.size_bytes for artifact in model.artifacts)
        if on_progress:
            on_progress(0, total_bytes)
        for artifact in model.artifacts:
            target = _safe_child(root, artifact.relative_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            if on_status and target.is_file():
                on_status(f"正在校验已有文件：{artifact.relative_path}（通过后直接复用）")
            if (
                target.is_file()
                and target.stat().st_size == artifact.size_bytes
                and file_sha256(target) == artifact.sha256.lower()
            ):
                completed_bytes += artifact.size_bytes
                if on_progress:
                    on_progress(completed_bytes, total_bytes)
                continue
            temporary = self.paths.temp / f"{model_id}-{target.name}.part"
            if temporary.is_file():
                with temporary.open("rb") as partial:
                    is_pointer = partial.read(len(_LFS_POINTER_PREFIX)) == _LFS_POINTER_PREFIX
                if is_pointer:
                    # Preserve the bad cache recoverably; it must never prefix
                    # the actual LFS object when resuming a resolve request.
                    temporary.rename(temporary.with_name(
                        f"{temporary.name}.invalid-lfs-pointer-{uuid.uuid4().hex}"
                    ))
                    if on_status:
                        on_status(f"{artifact.relative_path} 的旧断点是文件指针，已隔离并保留")
            if (
                temporary.is_file()
                and temporary.stat().st_size == artifact.size_bytes
                and file_sha256(temporary) == artifact.sha256.lower()
            ):
                temporary.replace(target)
                completed_bytes += artifact.size_bytes
                if on_progress:
                    on_progress(completed_bytes, total_bytes)
                continue
            failures = []
            downloaded = False
            for download_url in _download_urls(model, artifact):
                restart_without_range = False
                for attempt in range(3):
                    active_temporary = (
                        temporary.with_name(f"{temporary.name}.restart")
                        if restart_without_range else temporary
                    )
                    if on_status:
                        on_status(
                            f"正在下载：{artifact.relative_path} · "
                            f"{_download_host(download_url)} · 尝试 {attempt + 1}/3"
                        )
                    try:
                        offset = (
                            active_temporary.stat().st_size if active_temporary.is_file() else 0
                        )
                        # raw is only for small repository files. Fetch it whole:
                        # the endpoint may represent an LFS pointer, not the blob.
                        if restart_without_range or "/raw/" in download_url:
                            offset = 0
                        if offset > artifact.size_bytes:
                            active_temporary.unlink()
                            offset = 0
                        if offset < artifact.size_bytes:
                            headers = {"Accept-Encoding": "identity"}
                            if offset:
                                headers["Range"] = f"bytes={offset}-"
                            # Rebuild the client after TLS/connection failures instead
                            # of reusing a potentially broken connection pool. Keep
                            # certificate checks and the user's proxy enabled.
                            with httpx.Client(
                                timeout=httpx.Timeout(60, connect=15),
                                follow_redirects=True, trust_env=True,
                            ) as client:
                                with client.stream(
                                    "GET", download_url, headers=headers
                                ) as response:
                                    response.raise_for_status()
                                    if response.status_code == 206:
                                        content_range = response.headers.get("Content-Range", "")
                                        if not content_range.startswith(f"bytes {offset}-"):
                                            raise ModelIntegrityError(
                                                "下载服务器返回了错误的断点范围。"
                                            )
                                        mode = "ab" if offset else "wb"
                                    else:
                                        mode = "wb"
                                    chunks = response.iter_bytes()
                                    prefix = b""
                                    if "/raw/" in download_url:
                                        # Read enough to detect even a pointer
                                        # delivered in multiple network chunks.
                                        while len(prefix) < len(_LFS_POINTER_PREFIX):
                                            chunk = next(chunks, b"")
                                            if not chunk:
                                                break
                                            prefix += chunk
                                        if prefix.startswith(_LFS_POINTER_PREFIX):
                                            raise _RawLfsPointerError(
                                                "raw 地址返回 LFS 文件指针，改用真实文件下载地址"
                                            )
                                    with active_temporary.open(mode) as output:
                                        if prefix:
                                            output.write(prefix)
                                            if on_progress:
                                                on_progress(
                                                    completed_bytes + output.tell(), total_bytes
                                                )
                                        for chunk in chunks:
                                            output.write(chunk)
                                            if on_progress:
                                                on_progress(
                                                    completed_bytes + output.tell(), total_bytes
                                                )
                        if active_temporary.stat().st_size < artifact.size_bytes:
                            raise _IncompleteDownloadError(
                                f"下载连接提前结束，保留断点：{artifact.relative_path}"
                            )
                        if active_temporary.stat().st_size > artifact.size_bytes:
                            raise ModelIntegrityError(f"下载大小不符：{artifact.relative_path}")
                        if on_status:
                            on_status(f"正在校验下载文件：{artifact.relative_path}")
                        if file_sha256(active_temporary) != artifact.sha256.lower():
                            raise ModelIntegrityError(f"下载校验失败：{artifact.relative_path}")
                        active_temporary.replace(target)
                        if active_temporary != temporary:
                            temporary.unlink(missing_ok=True)
                        downloaded = True
                        break
                    except Exception as exc:
                        if isinstance(exc, ModelIntegrityError):
                            active_temporary.unlink(missing_ok=True)
                        if (
                            isinstance(exc, httpx.HTTPStatusError)
                            and exc.response.status_code == 416
                            and exc.request.headers.get("Range")
                            and attempt < 2
                        ):
                            restart_without_range = True
                            if on_status:
                                on_status(
                                    f"{artifact.relative_path} 不支持当前断点，"
                                    "重新获取该文件（原断点保留，其他已完成文件不重下）"
                                )
                            continue
                        retryable = isinstance(
                            exc, (httpx.TransportError, _IncompleteDownloadError)
                        )
                        if isinstance(exc, httpx.HTTPStatusError):
                            retryable = exc.response.status_code in {408, 425, 429} or (
                                500 <= exc.response.status_code < 600
                            )
                        if retryable and attempt < 2:
                            delay = (1, 3)[attempt]
                            if on_status:
                                on_status(
                                    f"{artifact.relative_path} 连接中断或服务繁忙，"
                                    f"{delay} 秒后重试 {attempt + 1}/2（保留已下载断点）"
                                )
                            time.sleep(delay)
                            continue
                        failures.append(f"{_download_host(download_url)}：{exc}")
                        break
                if downloaded:
                    break
            if not downloaded:
                detail = "；".join(failures)
                raise ModelUnavailableError(
                    f"所有下载通道均失败：{artifact.relative_path}。{detail}。"
                    "已完成文件和未完成断点均保留，可稍后重试；"
                    "若出现 SSL/EOF，请检查系统代理或更换网络后重试。"
                )
            completed_bytes += artifact.size_bytes
            if on_progress:
                on_progress(completed_bytes, total_bytes)
        if on_status:
            on_status("正在进行模型完整性校验，请稍候")
        self.verify(model_id)

    def delete(self, model_id: str) -> None:
        root = self.model_path(model_id).resolve()
        models_root = self.paths.models.resolve()
        if root == models_root or models_root not in root.parents:
            raise ValueError("拒绝删除模型目录之外的路径。")
        if root.exists():
            shutil.rmtree(root)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_child(root: Path, relative_path: str) -> Path:
    target = (root / relative_path).resolve()
    resolved_root = root.resolve()
    if target != resolved_root and resolved_root not in target.parents:
        raise ValueError("模型清单包含越界路径。")
    return target


def _download_urls(model: ManagedModel, artifact: ModelArtifact) -> tuple[str, ...]:
    relative_path = artifact.relative_path.lstrip("/")
    urls = [f"{mirror.rstrip('/')}/{relative_path}" for mirror in model.download_mirrors]
    urls.append(artifact.url)
    candidates = []
    for url in urls:
        # Small repository files can be fetched directly at the pinned revision,
        # avoiding resolve -> api/resolve-cache redirects on fragile TLS routes.
        if (
            _download_host(url) in {"hf-mirror.com", "huggingface.co"}
            and Path(artifact.relative_path).suffix.lower() in {".json", ".txt", ".jinja"}
            and artifact.size_bytes <= 1024 * 1024
        ):
            candidates.append(url.replace("/resolve/", "/raw/", 1))
        candidates.append(url)
    return tuple(dict.fromkeys(candidates))


def _download_host(url: str) -> str:
    return url.split("/", 3)[2] if "://" in url else url
