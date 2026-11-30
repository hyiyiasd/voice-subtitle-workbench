from __future__ import annotations

import os
import sys
from pathlib import Path


def configure_gpu_dll_directory() -> object | None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return None
    data_root = Path(os.environ.get("VST_DATA_ROOT", Path.cwd() / "data"))
    gpu_runtime = Path(
        os.environ.get("VST_GPU_RUNTIME_ROOT", data_root / "gpu-runtime")
    )
    gpu_bin = gpu_runtime / "cuda-12.9" / "bin"
    if not gpu_bin.is_dir():
        return None
    # This module is imported only after Qt has initialized in the dedicated
    # worker process. Updating that worker's PATH is therefore safe and is
    # required by CTranslate2's name-based CUDA loader.
    os.environ["PATH"] = f"{gpu_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    # Keep this handle alive so dependent CUDA DLLs are also discoverable by
    # Python extensions that use the modern Windows loader API.
    return os.add_dll_directory(gpu_bin)


GPU_DLL_DIRECTORY = configure_gpu_dll_directory()
