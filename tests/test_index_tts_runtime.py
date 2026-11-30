from pathlib import Path

import httpx

from voice_subtitle_translator.domain import VoiceRenderRequest
from voice_subtitle_translator.index_tts_runtime import IndexTTSClient


def test_index_request_separates_voice_emotion_and_inverts_speed(tmp_path: Path) -> None:
    import json

    root = tmp_path / "runtime"
    (root / "indextts").mkdir(parents=True)
    (root / "indextts/infer_v2_5.py").touch()
    (root / ".venv/Scripts").mkdir(parents=True)
    (root / ".venv/Scripts/python.exe").touch()
    client = IndexTTSClient(root, model_directory=tmp_path, logs_directory=tmp_path)
    captured = {}

    def handle(request):
        captured.update(json.loads(request.content))
        return httpx.Response(200, content=b"RIFF" + b"0" * 100)

    client._client = httpx.Client(
        base_url="http://127.0.0.1:12345", transport=httpx.MockTransport(handle)
    )
    output = tmp_path / "render.wav"
    try:
        client.render(VoiceRenderRequest(
            segment_id="one", text="你好", start_ms=0, end_ms=1000, voice_id="target",
            reference_audio_path="target-voice.wav", emotion_reference_path="japanese-source.wav",
            emotion_strength=0.6, speed_factor=1.2, output_path=str(output),
        ))
    finally:
        client.close()
    assert captured["reference_audio"] == "target-voice.wav"
    assert captured["emotion_audio"] == "japanese-source.wav"
    assert captured["emotion_strength"] == 0.6
    assert abs(captured["duration_factor"] - 1 / 1.2) < 1e-6
    assert output.is_file()
