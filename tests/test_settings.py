import json
import os
import sys
from pathlib import Path

from voice_subtitle_translator.paths import AppPaths, configure_library_environment
from voice_subtitle_translator.settings import GlobalSettings, SettingsStore


def _paths(root: Path) -> AppPaths:
    data = root / "data"
    return AppPaths(
        root=root,
        data=data,
        config=data / "config",
        models=data / "models",
        cache=data / "cache",
        logs=data / "logs",
        temp=data / "temp",
        gpu_runtime=data / "gpu-runtime",
    )


def test_global_translation_default_is_false_and_persists(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    store = SettingsStore(paths)
    assert store.load().last_translation_enabled is False
    store.save(GlobalSettings(last_translation_enabled=True))
    assert store.load().last_translation_enabled is True


def test_selected_asr_model_persists(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    store = SettingsStore(paths)
    store.save(GlobalSettings(asr_model="kotoba-whisper-v2-faster"))
    assert store.load().asr_model == "kotoba-whisper-v2-faster"


def test_coherent_dubbing_defaults_on_and_can_be_disabled(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    store = SettingsStore(paths)
    assert store.load().voice_coherent_phrases is True
    store.save(GlobalSettings(voice_coherent_phrases=False))
    assert store.load().voice_coherent_phrases is False


def test_translation_service_settings_persist_without_api_key(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    store = SettingsStore(paths)
    store.save(
        GlobalSettings(
            translation_provider="ollama",
            translation_base_url="http://127.0.0.1:11434/v1",
            translation_model="qwen2.5:7b",
            translation_local_model_path=r"data\models\translation\gguf\demo.gguf",
            translation_saved_prompt="保持人物语气自然",
        )
    )
    loaded = store.load()
    assert loaded.translation_provider == "ollama"
    assert loaded.translation_model == "qwen2.5:7b"
    assert loaded.translation_local_model_path.endswith("demo.gguf")
    assert loaded.translation_saved_prompt == "保持人物语气自然"
    assert "api_key" not in (paths.config / "settings.json").read_text(encoding="utf-8")


def test_legacy_cuda_setting_migrates_to_rtx50_profile(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    (paths.config / "settings.json").write_text(
        json.dumps({"asr_device": "cuda"}), encoding="utf-8"
    )
    loaded = SettingsStore(paths).load()
    assert loaded.asr_profile == "rtx50_int8_float16"
    assert loaded.asr_compute_type == "int8_float16"


def test_legacy_manually_saved_prompt_appears_in_prompt_library(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    (paths.config / "settings.json").write_text(
        json.dumps({"translation_saved_prompt": "保持自然口语"}), encoding="utf-8"
    )

    loaded = SettingsStore(paths).load()

    assert loaded.translation_prompt_library == [
        {"name": "默认提示词", "text": "保持自然口语"}
    ]


def test_index_upgrade_preserves_translation_and_voice_reference(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    reference = str(tmp_path / "voice.wav")
    (paths.config / "settings.json").write_text(json.dumps({
        "translation_provider": "local-gguf", "translation_saved_prompt": "自然语气",
        "voice_runtime_directory": "old-sovits-runtime", "voice_model_directory": "old-weights",
        "voice_reference_audio": reference, "voice_reference_text": "旧参考文本",
    }), encoding="utf-8")
    store = SettingsStore(paths)
    settings = store.load()
    assert settings.translation_provider == "local-gguf"
    assert settings.voice_reference_audio == reference
    assert settings.index_tts_runtime_directory == ""
    store.save(settings)
    saved = json.loads((paths.config / "settings.json").read_text(encoding="utf-8"))
    assert saved["translation_saved_prompt"] == "自然语气"
    assert "voice_runtime_directory" not in saved
    assert "voice_reference_text" not in saved


def test_paths_only_create_inside_given_root(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    assert (paths.data / "subtitles" / "原文").is_dir()
    assert (paths.data / "subtitles" / "译文").is_dir()
    assert (paths.data / "subtitles" / "双语").is_dir()
    assert (paths.models / "translation" / "gguf").is_dir()
    assert (paths.data / "runtime" / "llama.cpp").is_dir()
    for path in (
        paths.data,
        paths.config,
        paths.models,
        paths.cache,
        paths.logs,
        paths.temp,
        paths.gpu_runtime,
    ):
        assert tmp_path.resolve() in path.resolve().parents or path.resolve() == tmp_path.resolve()


def test_development_discovery_uses_local_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VST_DEV_ROOT", str(tmp_path))
    monkeypatch.delenv("VST_DATA_ROOT", raising=False)
    paths = AppPaths.discover()
    assert paths.root == tmp_path.resolve()
    assert paths.data == (tmp_path / ".local").resolve()
    assert os.fspath(paths.models).startswith(os.fspath(paths.data))


def test_frozen_gpu_runtime_is_outside_application_directory(
    tmp_path: Path, monkeypatch
) -> None:
    application = tmp_path / "voice-subtitle-translator" / "Voice Subtitle Workbench.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(application))
    paths = AppPaths.discover()
    assert paths.root == application.parent.resolve()
    assert paths.gpu_runtime == tmp_path / "voice-subtitle-translator-gpu-runtime"
    assert paths.root not in paths.gpu_runtime.parents


def test_library_environment_exposes_isolated_gpu_runtime(
    tmp_path: Path, monkeypatch
) -> None:
    paths = _paths(tmp_path)
    monkeypatch.delenv("VST_GPU_RUNTIME_ROOT", raising=False)
    configure_library_environment(paths)
    assert os.environ["VST_GPU_RUNTIME_ROOT"] == str(paths.gpu_runtime)
