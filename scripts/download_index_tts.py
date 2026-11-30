"""Download pinned official inference assets and verify published LFS hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def download(repo: str, destination: Path, names=None, *, exclude_prefix="") -> dict:
    api = HfApi()
    info = api.model_info(repo, files_metadata=True)
    revision = info.sha
    entries = {}
    for file in info.siblings:
        name = file.rfilename
        if names is not None and name not in names:
            continue
        if exclude_prefix and name.startswith(exclude_prefix):
            continue
        if name.startswith("."):
            continue
        print(f"Downloading {repo}@{revision[:12]}/{name}", flush=True)
        path = Path(hf_hub_download(repo, name, revision=revision, local_dir=destination))
        expected = getattr(file.lfs, "sha256", None) if file.lfs else None
        if expected:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise RuntimeError(f"SHA-256 mismatch: {repo}/{name}")
            entries[name] = expected
    return {"repository": repo, "revision": revision, "verified_sha256": entries}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()
    root = Path(args.model_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    manifest = [download("IndexTeam/IndexTTS-2.5", root, exclude_prefix="qwen0.6bemo4-merge/")]
    cache = root / "hf_cache"
    manifest.append(download(
        "facebook/w2v-bert-2.0", cache / "w2v-bert-2.0",
        {"config.json", "model.safetensors", "preprocessor_config.json"},
    ))
    manifest.append(download("funasr/campplus", cache, {"campplus_cn_common.bin"}))
    manifest.append(download(
        "nvidia/bigvgan_v2_22khz_80band_256x", cache / "bigvgan",
        {"config.json", "bigvgan_generator.pt"},
    ))
    (root / "download-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("All IndexTTS-2.5 inference assets downloaded and verified.", flush=True)


if __name__ == "__main__":
    main()
