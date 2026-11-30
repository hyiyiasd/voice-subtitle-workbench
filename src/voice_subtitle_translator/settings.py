from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .paths import AppPaths


@dataclass(slots=True)
class GlobalSettings:
    last_translation_enabled: bool = False
    window_geometry: str = ""
    last_project: str = ""
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"
    asr_profile: str = "cpu_int8"
    asr_model: str = "reazonspeech-k2-ja"
    translation_provider: str = ""
    translation_base_url: str = ""
    translation_model: str = ""
    translation_structured_output: bool = False
    translation_local_model_path: str = ""
    translation_saved_prompt: str = ""
    translation_prompt_library: list[dict[str, str]] = field(default_factory=list)
    emotion_recognition_enabled: bool = False
    index_tts_runtime_directory: str = ""
    index_tts_model_directory: str = ""
    voice_reference_audio: str = ""
    voice_use_emotion_references: bool = True
    voice_emotion_strength: float = 0.8
    voice_output_format: str = "follow"
    voice_max_speed_factor: float = 1.2
    voice_coherent_phrases: bool = True


class SettingsStore:
    def __init__(self, paths: AppPaths) -> None:
        self._path = paths.config / "settings.json"

    def load(self) -> GlobalSettings:
        if not self._path.exists():
            return GlobalSettings()
        try:
            value = json.loads(self._path.read_text(encoding="utf-8"))
            if "asr_profile" not in value:
                if value.get("asr_device") == "cuda":
                    value["asr_profile"] = "rtx50_int8_float16"
                    value["asr_compute_type"] = "int8_float16"
                else:
                    value["asr_profile"] = "cpu_int8"
                    value["asr_compute_type"] = "int8"
            if (
                value.get("translation_saved_prompt")
                and not value.get("translation_prompt_library")
            ):
                value["translation_prompt_library"] = [
                    {
                        "name": "默认提示词",
                        "text": str(value["translation_saved_prompt"]),
                    }
                ]
            # Keep the user's reference WAV when upgrading from GPT-SoVITS.
            # Obsolete runtime and weight paths are not interpreted as IndexTTS paths.
            if not value.get("voice_reference_audio") and value.get("voice_model_directory"):
                legacy = Path(value["voice_model_directory"])
                if legacy.is_dir():
                    reference = next(iter(sorted(legacy.rglob("*.wav"))), None)
                    if reference:
                        value["voice_reference_audio"] = str(reference.resolve())
            allowed = {item.name for item in fields(GlobalSettings)}
            return GlobalSettings(**{key: item for key, item in value.items() if key in allowed})
        except (OSError, ValueError, TypeError):
            return GlobalSettings()

    def save(self, settings: GlobalSettings) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(asdict(settings), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self._path)
