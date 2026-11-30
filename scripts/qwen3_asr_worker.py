"""Isolated offline Qwen3-ASR native/CTC worker. No model downloads here."""
from __future__ import annotations

import contextlib
import json
import os
import sys
import unicodedata
from pathlib import Path

# Source checkout and frozen distribution both supply these two small modules.
source_modules = Path(__file__).resolve().parents[1] / "src" / "voice_subtitle_translator"
if source_modules.is_dir():
    sys.path.insert(0, str(source_modules))
from ipc import decode_message, encode_message  # noqa: E402
from qwen3_alignment import (  # noqa: E402
    align_characters,
    frame_regions,
    refine_cue_boundaries,
    subtitle_cues,
)
from qwen3_chunking import (  # noqa: E402
    QwenOutputLimitError,
    output_was_truncated,
    recognize_adaptively,
)


def load_ctc(path):
    import torch
    from torch import nn

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["schema"] not in {"asr_ctc_alignment_head_v1", "asr_ctc_alignment_head_v2"}:
        raise ValueError("不支持的 CTC 对齐头格式。")

    class ResidualConvBlock(nn.Module):
        def __init__(self, channels, dilation):
            super().__init__()
            self.norm = nn.LayerNorm(channels)
            self.depthwise = nn.Conv1d(channels, channels, 5, padding=2*dilation,
                                       dilation=dilation, groups=channels)
            self.pointwise = nn.Conv1d(channels, channels, 1)
            self.activation = nn.GELU()
            self.dropout = nn.Dropout(0.0)

        def forward(self, x):
            y = self.norm(x).transpose(1, 2)
            y = self.pointwise(self.activation(self.depthwise(y)))
            return x + self.dropout(y.transpose(1, 2))

    class CtcAlignmentHead(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = payload["hidden_dim"]
            upsample = payload["upsample"]
            self.input_norm = nn.LayerNorm(payload["input_dim"])
            self.project = nn.Linear(payload["input_dim"], hidden)
            self.expand = nn.ConvTranspose1d(hidden, hidden, upsample, stride=upsample)
            self.blocks = nn.ModuleList([
                ResidualConvBlock(hidden, 2**i) for i in range(payload["blocks"])
            ])
            self.output_norm = nn.LayerNorm(hidden)
            self.classifier = nn.Linear(hidden, payload["vocab"]["size"])
            classes = payload.get("frame_classes") or ()
            self.frame_classifier = nn.Linear(hidden, len(classes)) if classes else None

        def forward_with_frames(self, features):
            x = self.project(self.input_norm(features))
            x = self.expand(x.transpose(1, 2)).transpose(1, 2)
            for block in self.blocks:
                x = block(x)
            x = self.output_norm(x)
            frame_probs = (
                self.frame_classifier(x).softmax(-1)
                if self.frame_classifier is not None else None
            )
            return self.classifier(x).log_softmax(-1), frame_probs

        def forward(self, features):
            return self.forward_with_frames(features)[0]

    head = CtcAlignmentHead().eval()
    head.load_state_dict(payload["state_dict"], strict=True)
    return head, payload


def has_spoken_text(text):
    """Punctuation/emoji alone is not a phonetic target for forced alignment."""
    return any(
        unicodedata.category(char).startswith(("L", "N"))
        for char in unicodedata.normalize("NFKC", text)
    )


def is_vocalisation_only(regions, duration_ms, *, speech_detected=False):
    """Conservative preflight: uncertain/quiet speech still goes through ASR."""
    if (duration_ms <= 0 or speech_detected
            or any(item["label"] == "speech" for item in regions)):
        return False
    audible_ms = sum(
        item["end_ms"] - item["start_ms"]
        for item in regions if item["label"] == "vocalisation"
    )
    return audible_ms >= max(500, duration_ms * 0.65)


def alignment_result(log_probs, text, payload, regions, *, duration_ms):
    """Keep unspoken vocalisations separate from phonetic character alignment.

    Ellipses are visible review placeholders, never invented Japanese dialogue.
    Frame events remain available in the task metadata even for normal speech.
    """
    warnings = []
    if not has_spoken_text(text):
        audible = [item for item in regions if item["label"] != "silence"]
        if audible:
            speech = any(item["label"] == "speech" for item in audible)
            warnings.append(
                "检测到说话但未识别出有效台词，已按发声区间保留“...”，请复核。"
                if speech else "非语言发声已按检测区间保留“...”，未虚构台词。"
            )
            return {
                "cues": [{"text": "...", "start_ms": item["start_ms"],
                          "end_ms": item["end_ms"]} for item in audible],
                "warnings": warnings,
                "alignment": "segment-fallback" if speech else "vocalisation",
            }
        if text:
            return {
                "cues": [{"text": text, "start_ms": 0, "end_ms": duration_ms}],
                "warnings": ["只有符号且无可靠发声区间，保留片段时间戳，请复核。"],
                "alignment": "segment-fallback",
            }
        return {"cues": [], "warnings": [], "alignment": "ctc-frame"}
    try:
        characters = align_characters(
            log_probs, text, payload["vocab"],
            frame_ms=1000 / 13 / payload["upsample"],
        )
        cues = subtitle_cues(characters, duration_ms=duration_ms)
        if not cues:
            raise ValueError("没有可对齐的发音字符")
        cues = refine_cue_boundaries(cues, regions, duration_ms=duration_ms)
        alignment = "ctc-frame" if regions else "ctc"
    except ValueError as exc:
        warnings.append(f"CTC 对齐失败，保留片段级时间戳：{exc}")
        cues = [{"text": text, "start_ms": 0, "end_ms": duration_ms}]
        alignment = "segment-fallback"
    return {"cues": cues, "warnings": warnings, "alignment": alignment}


class Recognizer:
    def __init__(self, params):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        path = Path(params["model_path"])
        self.key = (str(path), params.get("device", "cuda"))
        self.device = self.key[1]
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Qwen3-ASR 无法使用 CUDA；不会自动改为 CPU。")
        self.dtype = (
            torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float16 if self.device == "cuda" else torch.float32
        )
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            str(path), dtype=self.dtype, local_files_only=True,
            attn_implementation="sdpa",
        ).to(self.device).eval()
        self.head, self.payload = load_ctc(path / "ctc_aligner_jav_vocalisation_v3.pt")

    def transcribe(self, params):
        import soundfile as sf

        chunk = params["chunk"]
        samples, rate = sf.read(chunk["path"], dtype="float32")
        if rate != 16_000 or samples.ndim != 1:
            raise ValueError("Qwen3-ASR 输入必须是 16kHz 单声道音频。")
        duration = min(round(len(samples) / rate * 1000), chunk["end_ms"]-chunk["start_ms"])
        if duration <= 0:
            return {"candidates": []}
        samples = samples[:round(duration * rate / 1000)]
        return recognize_adaptively(
            samples, rate, chunk["start_ms"], chunk["start_ms"] + duration,
            self._recognize_samples,
            on_retry=lambda start, end, depth: print(
                f"Qwen ASR limit: {start}–{end}ms; splitting (depth {depth}/4)",
                file=sys.stderr, flush=True,
            ),
        )

    def _recognize_samples(self, samples, rate, start_ms, end_ms):
        import torch

        duration = end_ms - start_ms
        with torch.inference_mode():
            inputs = self.processor.apply_transcription_request(
                audio=samples, language="Japanese", return_tensors="pt",
                processor_kwargs={"audio_kwargs": {"sampling_rate": rate}},
            ).to(self.device, self.dtype)
            encoded = self.model.get_audio_features(
                input_features=inputs["input_features"],
                input_features_mask=inputs["input_features_mask"],
            )
            features = encoded.pooler_output.float().cpu()
            ctc, frames = self.head.forward_with_frames(features.unsqueeze(0))
            log_probs = ctc[0].numpy()
            regions = frame_regions(
                frames[0].numpy(), self.payload.get("frame_classes", []),
                frame_ms=1000 / 13 / self.payload["upsample"], duration_ms=duration,
            ) if frames is not None else []
            # Do not ask the language decoder to turn a confidently non-linguistic
            # clip into hundreds of repeated words. Unknown clips still use ASR.
            # Even a short confident speech island (<80 ms) must prevent the
            # preflight shortcut; display-event filtering must not drop words.
            speech_detected = frames is not None and bool(
                (frames[0, :, self.payload["frame_classes"].index("speech")] >= 0.60).any()
            )
            if is_vocalisation_only(regions, duration, speech_detected=speech_detected):
                return self._pack_result(
                    alignment_result(log_probs, "", self.payload, regions,
                                     duration_ms=duration), regions, start_ms,
                )
            output = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            generated = output[0, inputs["input_ids"].shape[1]:]
            eos = self.model.generation_config.eos_token_id
            if eos is None:
                eos = self.model.config.eos_token_id
            if output_was_truncated(generated, 512, eos):
                raise QwenOutputLimitError("Qwen3-ASR 当前片段输出被生成上限截断。")
            text = self.processor.decode(generated, return_format="transcription_only").strip()
        return self._pack_result(
            alignment_result(log_probs, text, self.payload, regions, duration_ms=duration),
            regions, start_ms,
        )

    def _pack_result(self, result, regions, start_ms):
        return {
            "candidates": [dict(
                text=cue["text"], language="ja", confidence=None,
                start_ms=start_ms + cue["start_ms"],
                end_ms=start_ms + cue["end_ms"],
            ) for cue in result["cues"]],
            "warnings": result["warnings"],
            "device": self.device, "dtype": str(self.dtype),
            "alignment": result["alignment"],
            "frame_events": [dict(item, start_ms=start_ms + item["start_ms"],
                                  end_ms=start_ms + item["end_ms"]) for item in regions],
        }


def main():
    import torch
    import transformers

    if "--check-runtime" in sys.argv:
        from transformers import AutoModelForMultimodalLM, AutoProcessor  # noqa: F401

        status = {"engine": "qwen3-asr-native", "torch": torch.__version__,
                  "transformers": transformers.__version__, "cuda": torch.version.cuda,
                  "cuda_available": torch.cuda.is_available()}
        if not status["cuda_available"]:
            raise RuntimeError("Qwen3-ASR 环境未检测到可用 CUDA。")
        if "--runtime-root" in sys.argv:
            root = Path(sys.argv[sys.argv.index("--runtime-root") + 1])
            (root / "deployment.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(json.dumps(status), flush=True)
        return
    protocol_stdout = sys.stdout
    recognizer = None
    for line in sys.stdin:
        request = {}
        try:
            request = decode_message(line)
            method = request["method"]
            with contextlib.redirect_stdout(sys.stderr):
                if method == "shutdown":
                    recognizer = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    result = {"shutdown": True}
                elif method == "ping":
                    result = {"alive": True, "cuda": torch.cuda.is_available()}
                elif method == "asr.transcribe":
                    params = request["params"]
                    key = (str(Path(params["model_path"])), params.get("device", "cuda"))
                    if recognizer is None or recognizer.key != key:
                        recognizer = Recognizer(params)
                    result = recognizer.transcribe(params)
                else:
                    raise ValueError(f"未知 Qwen3-ASR 方法：{method}")
            response = {"id": request.get("id"), "result": result}
        except Exception as exc:
            import traceback

            traceback.print_exc(file=sys.stderr)
            response = {"id": request.get("id"), "error": {
                "code": type(exc).__name__, "message": str(exc),
            }}
        protocol_stdout.write(encode_message(response) + "\n")
        protocol_stdout.flush()
        if response.get("result", {}).get("shutdown"):
            break


if __name__ == "__main__":
    main()
