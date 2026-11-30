"""Exercise the real GPU path without touching an existing project or final media."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from voice_subtitle_translator.domain import DubbingSettings
from voice_subtitle_translator.dubbing import DubbingService
from voice_subtitle_translator.media import wav_duration_ms
from voice_subtitle_translator.paths import AppPaths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--runtime-root", required=True)
    args = parser.parse_args()
    data = Path(args.data_dir).resolve()
    runtime = Path(args.runtime_root).resolve()
    root = data / "temp" / "index-dubbing-smoke"
    root.mkdir(parents=True, exist_ok=True)
    paths = AppPaths(
        root=data.parent, data=root / "data", config=root / "data/config",
        models=data / "models", cache=root / "data/cache", logs=data / "logs",
        temp=root / "data/temp", gpu_runtime=data / "gpu-runtime",
    )
    paths.ensure()
    references = sorted((data / "cache/dubbing").glob("*/emotion/*.wav"))
    reference = next(
        (path for path in references if 3000 <= wav_duration_ms(path) <= 15000),
        data / "voices/Liuying.wav",
    )
    media = root / "source.mp4"
    subprocess.run([
        str(runtime / "ffmpeg.exe"), "-nostdin", "-hide_banner", "-loglevel", "error",
        "-y", "-f", "lavfi", "-i", "color=c=black:s=320x180:r=25",
        "-i", str(reference), "-t", "8", "-shortest", "-c:v", "mpeg4",
        "-c:a", "aac", str(media),
    ], check=True)
    srt = root / "zh.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:08,000\n你好，欢迎回来。\n", encoding="utf-8")
    service = DubbingService(paths, DubbingSettings(
        runtime_directory=str(runtime), model_directory=str(data / "models/tts/IndexTTS-2.5"),
        reference_audio_path=str(data / "voices/Liuying.wav"),
        use_emotion_references=True, emotion_strength=0.8,
    ))
    result = service.generate_draft(
        media, srt, on_progress=lambda stage, done, total: print(stage, done, total, flush=True)
    )
    preview = service.create_preview(media, srt)
    merged = service.merge(media, srt)
    print(json.dumps({
        "emotion_reference": str(reference), "voice": result.voice_timeline_path,
        "mixed": result.mixed_audio_path, "preview": str(preview), "merged": str(merged),
        "overflow": list(result.overflow_segment_ids),
    }, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
