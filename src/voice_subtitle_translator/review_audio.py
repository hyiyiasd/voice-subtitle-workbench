"""Second-pass local recognition of a single subtitle, without editing the project."""

from __future__ import annotations

import shutil
import subprocess
import wave
from collections.abc import Callable
from dataclasses import asdict
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .domain import ASRCandidate, AudioChunk, ModelDescriptor
from .gpu_runtime import GPURuntimeManager
from .media import SpeechRange, extract_wav_range, wav_duration_ms
from .model_manager import ModelManager
from .paths import AppPaths
from .project import quick_file_fingerprint
from .qwen3_runtime import Qwen3ASRRuntime
from .transcription import TranscriptionCancelledError
from .worker_client import WorkerClient

_PROVIDERS = {
    "ctranslate2": "faster-whisper",
    "sherpa-onnx": "reazonspeech-k2",
    "transformers-qwen3-asr": "qwen3-asr",
}
_MAX_TARGET_MS = 25_000
_MAX_PADDING_MS = 2_000


def available_review_models(
    paths: AppPaths, model_manager: ModelManager, *, exclude_model_id: str | None = None,
) -> list[ModelDescriptor]:
    """Return installed Japanese-capable models without downloading anything."""
    qwen_runtime = Qwen3ASRRuntime(paths)
    ready: list[ModelDescriptor] = []
    for identity, model in model_manager.models.items():
        descriptor = model.descriptor
        if (identity == exclude_model_id or not model_manager.is_runnable_asr(identity)
                or not {"ja", "multilingual"}.intersection(descriptor.languages)
                or descriptor.runtime == "sherpa-onnx" and identity.endswith("ja-en")
                or not model_manager.is_installed(identity)):
            continue
        if descriptor.runtime == "transformers-qwen3-asr" and not qwen_runtime.is_ready():
            continue
        ready.append(descriptor)
    return ready


class AudioReviewService:
    def __init__(
        self, *, paths: AppPaths, model_manager: ModelManager, ffmpeg_path: Path,
    ) -> None:
        self.paths = paths
        self.model_manager = model_manager
        self.ffmpeg_path = ffmpeg_path

    def run(
        self, media_path: Path, start_ms: int, end_ms: int, *, model_id: str,
        device: str = "cpu", compute_type: str | None = None, padding_ms: int = 1_000,
        should_stop: Callable[[], bool] | None = None,
        on_worker_change: Callable[[WorkerClient | None], None] | None = None,
    ) -> ASRCandidate | None:
        """Return a Japanese recognition candidate, not a verified correction."""
        def check_stop() -> None:
            if should_stop and should_stop():
                raise TranscriptionCancelledError("字幕语音复核已取消。")

        check_stop()
        if (type(start_ms) is not int or type(end_ms) is not int
                or not 0 <= start_ms < end_ms or end_ms - start_ms > _MAX_TARGET_MS):
            raise ValueError("字幕复核需要有效时间轴，且单句不能超过 25 秒。")
        if type(padding_ms) is not int or not 0 <= padding_ms <= _MAX_PADDING_MS:
            raise ValueError("复核上下文音频扩展必须为 0–2000 毫秒。")
        media = Path(media_path)
        if not media.is_file():
            raise FileNotFoundError("没有可用的原媒体，无法进行音频复核。")
        models = {item.id: item for item in available_review_models(self.paths, self.model_manager)}
        if model_id not in models:
            raise ValueError("请选择已安装、可运行的日语识别模型。不会自动下载模型。")
        provider = _PROVIDERS[models[model_id].runtime]
        is_qwen = provider == "qwen3-asr"
        if device not in {"cpu", "cuda"}:
            raise ValueError("复核设备必须为 cpu 或 cuda。")
        if provider == "reazonspeech-k2":
            # The packaged int8 Whisper CUDA profile is not a sherpa ONNX profile.
            device = "cpu"
            # This provider labels the entire clip with its one result, so do not
            # add any extra context that cannot be separated from the target cue.
            padding_ms = 0
        if device == "cuda" and not is_qwen and not GPURuntimeManager(self.paths).is_installed():
            raise RuntimeError("复核模型需要已安装的 GPU 运行库，或请选择 CPU 模式。")
        if is_qwen:
            compute_type = "bfloat16" if device == "cuda" else "float32"
        else:
            compute_type = compute_type or ("int8_float16" if device == "cuda" else "int8")
        # This is the same manager-side checksum and admission check as full ASR.
        self.model_manager.verify(model_id)
        check_stop()
        model_path = self.model_manager.model_path(model_id)
        target = SpeechRange(start_ms, end_ms)
        padded = SpeechRange(max(0, start_ms - padding_ms), end_ms + padding_ms)
        self.paths.temp.mkdir(parents=True, exist_ok=True)
        try:
            with TemporaryDirectory(prefix="review-", dir=self.paths.temp) as folder:
                clip = Path(folder) / "clip.wav"
                client = (Qwen3ASRRuntime(self.paths).worker() if is_qwen
                          else WorkerClient(cwd=self.paths.root))
                with client as worker:
                    if on_worker_change:
                        on_worker_change(worker)
                    for requested in (padded, target) if padded != target else (target,):
                        check_stop()
                        duration = _extract_clip(
                            self.paths, self.ffmpeg_path, media, clip, requested,
                        )
                        check_stop()
                        actual_end = requested.start_ms + duration
                        if actual_end <= target.start_ms:
                            continue
                        chunk = AudioChunk(str(uuid4()), str(clip), requested.start_ms,
                                           min(actual_end, requested.end_ms), "ja")
                        reply = worker.call("asr.transcribe", {
                            "provider": provider, "model_id": model_id,
                            "model_path": str(model_path), "language": "ja", "device": device,
                            "compute_type": compute_type, "chunk": asdict(chunk),
                        })
                        check_stop()
                        exact = requested == target
                        if (not exact and is_qwen
                                and reply.get("alignment") not in {"ctc", "ctc-frame"}):
                            continue
                        candidates = [ASRCandidate(**item) for item in reply["candidates"]]
                        candidate = _pick_candidate(candidates, target, exact=exact)
                        if candidate:
                            return candidate
        except Exception as exc:
            if not isinstance(exc, TranscriptionCancelledError):
                check_stop()
            raise
        finally:
            if on_worker_change:
                on_worker_change(None)
        return None


def _pick_candidate(
    candidates: list[ASRCandidate], target: SpeechRange, *, exact: bool,
) -> ASRCandidate | None:
    # Punctuation-only/vocalisation cues are not alternative words.
    overlapping = sorted(
        (item for item in candidates if item.start_ms < item.end_ms
         and item.start_ms < target.end_ms and target.start_ms < item.end_ms
         and any(char.isalnum() for char in item.text)),
        key=lambda item: (item.start_ms, item.end_ms),
    )
    if not overlapping or any(
        item.start_ms < target.start_ms or item.end_ms > target.end_ms for item in overlapping
    ):
        return None
    if len(overlapping) == 1:
        item = overlapping[0]
        if exact or (item.end_ms - item.start_ms) * 2 >= target.end_ms - target.start_ms:
            return item
        return None
    if not exact or any(first.end_ms > second.start_ms
                        for first, second in zip(overlapping, overlapping[1:], strict=False)):
        return None
    # Multiple ordered pieces from the exact audio window belong to the same
    # review. Never combine pieces from the padded transcription.
    return ASRCandidate(overlapping[0].start_ms, overlapping[-1].end_ms,
                        "".join(item.text.strip() for item in overlapping), "ja")


def _extract_clip(
    paths: AppPaths, ffmpeg_path: Path, source: Path, output: Path, value: SpeechRange,
) -> int:
    # Prefer the same normalized input as main ASR if it is already cached;
    # do not regenerate/cache the whole source just to review one sentence.
    cached = paths.cache / "audio" / (quick_file_fingerprint(source) + ".wav")
    for wav in (cached, source):
        if wav.suffix.lower() != ".wav" or not wav.is_file():
            continue
        try:
            with wave.open(str(wav), "rb") as reader:
                format_info = (reader.getnchannels(), reader.getsampwidth(), reader.getframerate())
                is_ready = format_info == (1, 2, 16_000)
                if is_ready and reader.getnframes() <= value.start_ms * 16:
                    return 0
            if is_ready:
                extract_wav_range(wav, output, value)
                return wav_duration_ms(output)
        except (wave.Error, EOFError):
            # Compressed WAV or an invalid cache: let FFmpeg decode the source.
            continue
    ffmpeg = str(ffmpeg_path) if ffmpeg_path.is_file() else shutil.which("ffmpeg")
    if not ffmpeg:
        return _extract_clip_with_pyav(source, output, value)
    result = subprocess.run([
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{value.start_ms / 1000:.3f}", "-i", str(source),
        "-t", f"{(value.end_ms - value.start_ms) / 1000:.3f}",
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(output),
    ], capture_output=True, timeout=45, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-500:]
        raise RuntimeError(f"无法截取字幕对应的音频片段：{detail}")
    return wav_duration_ms(output)


def _extract_clip_with_pyav(source: Path, output: Path, value: SpeechRange) -> int:
    """Use the bundled PyAV decoder without materializing the full recording."""
    import av

    rate = 16_000
    begin = value.start_ms * 16
    end = value.end_ms * 16
    # The cached audio and the normal PyAV path use the first audio track. When
    # falling back here, stream PCM samples until the requested window rather
    # than caching the entire source or relying on imprecise container seeks.
    try:
        with av.open(str(source)) as container, wave.open(str(output), "wb") as writer:
            if not container.streams.audio:
                raise ValueError("媒体不含可用的音轨。")
            writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
            decoded = written = 0
            for frame in chain(container.decode(audio=0), (None,)):
                for data in resampler.resample(frame):
                    last = decoded + data.samples
                    first_sample = max(0, begin - decoded)
                    last_sample = min(data.samples, end - decoded)
                    if last_sample > first_sample:
                        samples = data.to_ndarray().reshape(-1)[first_sample:last_sample]
                        writer.writeframes(samples.tobytes())
                        written += len(samples)
                    decoded = last
                    if decoded >= end:
                        return round(written * 1000 / rate)
            return round(written * 1000 / rate)
    except av.FFmpegError as exc:
        raise RuntimeError(f"无法解码字幕对应的音频片段：{exc}") from exc
