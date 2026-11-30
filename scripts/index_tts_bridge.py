"""Runs in the isolated IndexTTS environment, never inside the Qt process."""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def serve(args) -> None:
    sys.path.insert(0, str(Path(args.runtime_root).resolve()))
    import torch
    from indextts.infer_v2_5 import IndexTTS2

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用。请安装支持 RTX 5070 的 PyTorch CUDA 12.8 环境。")
    print(f"IndexTTS-2.5 CUDA: {torch.cuda.get_device_name(0)}", flush=True)
    model_dir = str(Path(args.model_dir).resolve())
    model = IndexTTS2(
        cfg_path=str(Path(model_dir) / "config.yaml"), model_dir=model_dir,
        device="cuda:0", use_bf16=True, use_cuda_kernel=False,
        use_deepspeed=False, use_torch_compile=False, use_qwen_emo=False,
    )
    token = os.environ["VST_INDEX_API_TOKEN"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def authorized(self) -> bool:
            if self.headers.get("Authorization") != f"Bearer {token}":
                self.send_error(403)
                return False
            return True

        def do_GET(self):  # noqa: N802
            if self.authorized():
                self.send_response(200 if self.path == "/health" else 404)
                self.end_headers()

        def do_POST(self):  # noqa: N802
            if not self.authorized():
                return
            if self.path != "/render":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length < 100_000:
                self.send_error(400)
                return
            output = None
            try:
                value = json.loads(self.rfile.read(length))
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as file:
                    output = Path(file.name)
                emotion = value.get("emotion_audio") or None
                with torch.inference_mode():
                    model.infer(
                        spk_audio_prompt=value["reference_audio"],
                        text=value["text"], lang="ZH", output_path=str(output),
                        emo_audio_prompt=emotion,
                        emo_alpha=max(0.0, min(1.0, float(value.get("emotion_strength", 0.8)))),
                        duration_factor=max(0.5, min(1.0, float(value.get("duration_factor", 1)))),
                        use_random=False, verbose=False, max_text_tokens_per_segment=100,
                    )
                audio = output.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(audio)))
                self.end_headers()
                self.wfile.write(audio)
            except Exception as exc:
                traceback.print_exc()
                self.send_response(500)
                self.end_headers()
                self.wfile.write(str(exc).encode("utf-8", errors="replace"))
            finally:
                if output is not None:
                    output.unlink(missing_ok=True)
                gc.collect()
                torch.cuda.empty_cache()

    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


def separate(args) -> None:
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，无法进行 GPU 人声分离。")
    torch.hub.set_dir(str(Path(args.model_cache).resolve()))
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    prepared = output / "input.wav"
    subprocess.run(
        [args.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
         "-i", args.input, "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le",
         str(prepared)], check=True,
    )
    audio, rate = sf.read(str(prepared), dtype="float32", always_2d=True)
    wav = torch.from_numpy(audio.T.copy())
    model = get_model("htdemucs").to("cuda").eval()
    reference = wav.mean(0)
    mean, std = reference.mean(), reference.std().clamp_min(1e-6)
    with torch.inference_mode():
        estimates = apply_model(
            model, ((wav - mean) / std).unsqueeze(0),
            device="cuda", shifts=0, split=True, overlap=0.25, progress=True,
        )[0].cpu() * std + mean
    vocal_index = model.sources.index("vocals")
    vocals = estimates[vocal_index]
    background = sum(
        estimates[index] for index in range(len(model.sources)) if index != vocal_index
    )
    sf.write(str(output / "vocals.wav"), vocals.T.numpy(), rate, subtype="PCM_16")
    sf.write(str(output / "background.wav"), background.T.numpy(), rate, subtype="PCM_16")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    server = sub.add_parser("serve")
    server.add_argument("--runtime-root", required=True)
    server.add_argument("--model-dir", required=True)
    server.add_argument("--port", type=int, required=True)
    splitter = sub.add_parser("separate")
    splitter.add_argument("--input", required=True)
    splitter.add_argument("--output", required=True)
    splitter.add_argument("--ffmpeg", required=True)
    splitter.add_argument("--model-cache", required=True)
    args = parser.parse_args()
    serve(args) if args.mode == "serve" else separate(args)


if __name__ == "__main__":
    main()
