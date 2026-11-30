from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--separation-cache", required=True)
    args = parser.parse_args()
    import fugashi
    import torch
    import wetext
    from demucs.pretrained import get_model
    from indextts.infer_v2_5 import IndexTTS2  # noqa: F401

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    fugashi.Tagger()
    wetext.Normalizer(lang="zh")
    root = Path(args.runtime_root).resolve()
    model = Path(args.model_dir).resolve()
    for name in (
        "config.yaml", "codec.pth", "gpt.pth", "s2mel.pth", "feat1.pt", "feat2.pt",
        "wav2vec2bert_stats.pt", "hf_cache/w2v-bert-2.0/model.safetensors",
        "hf_cache/w2v-bert-2.0/preprocessor_config.json", "hf_cache/campplus_cn_common.bin",
        "hf_cache/bigvgan/bigvgan_generator.pt", "download-manifest.json",
    ):
        if not (model / name).is_file():
            raise FileNotFoundError(model / name)
    torch.hub.set_dir(str(Path(args.separation_cache).resolve()))
    get_model("htdemucs")
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    (root / "deployment.json").write_text(json.dumps({
        "engine": "indextts-2.5", "source_revision": revision,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "precision": "bf16",
        "emotion_input": "separate_audio", "models": str(model),
    }, indent=2), encoding="utf-8")
    print("INDEX_TTS_RUNTIME_READY", flush=True)


if __name__ == "__main__":
    main()
