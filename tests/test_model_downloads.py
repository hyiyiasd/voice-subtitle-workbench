import hashlib
import json
from dataclasses import replace

import httpx
import pytest
from test_vad_models_transcription import _paths

from voice_subtitle_translator.model_manager import (
    ModelManager,
    ModelUnavailableError,
    _download_urls,
)


def _manager(tmp_path):
    content = b"small test-owned model data"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": [{
        "id": "download-test", "display_name": "Test", "source": "https://model.invalid",
        "version": "1", "license": "MIT", "size_bytes": len(content), "languages": ["ja"],
        "recommended_vram_mb": 0, "runtime": "test", "downloadable": True,
        "artifacts": [{"url": "https://model.invalid/model.bin", "relative_path": "model.bin",
                       "sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content)}],
    }]}), encoding="utf-8")
    return ModelManager(_paths(tmp_path), manifest), content


@pytest.mark.parametrize("server_resumes", [True, False])
def test_download_continues_partial_or_restarts_when_range_is_ignored(
    tmp_path, monkeypatch, server_resumes,
):
    manager, content = _manager(tmp_path)
    partial = manager.paths.temp / "download-test-model.bin.part"
    partial.write_bytes(content[:6])
    requests = []

    def handler(request):
        requests.append(request)
        assert request.headers["Range"] == "bytes=6-"
        if server_resumes:
            return httpx.Response(206, content=content[6:], headers={
                "Content-Range": f"bytes 6-{len(content)-1}/{len(content)}",
            })
        return httpx.Response(200, content=content)

    client_class = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client_class(
        **kwargs, transport=httpx.MockTransport(handler)
    ))
    manager.download("download-test")
    assert len(requests) == 1
    manager.verify("download-test")
    assert not partial.exists()


def test_offline_download_does_not_construct_http_client(tmp_path, monkeypatch):
    manager, _ = _manager(tmp_path)

    def forbidden(**kwargs):
        raise AssertionError("HTTP client must not be created")

    monkeypatch.setattr(httpx, "Client", forbidden)
    with pytest.raises(ModelUnavailableError, match="离线"):
        manager.download("download-test", offline=True)


@pytest.mark.parametrize("failure", ["ssl", 429, 503])
def test_transient_download_errors_rebuild_clients_and_retry(tmp_path, monkeypatch, failure):
    manager, content = _manager(tmp_path)
    requests = []
    client_options = []
    sleeps = []
    statuses = []

    def handler(request):
        requests.append(request)
        if len(requests) <= 2:
            if failure == "ssl":
                raise httpx.ConnectError("[SSL: UNEXPECTED_EOF_WHILE_READING]", request=request)
            return httpx.Response(failure)
        return httpx.Response(200, content=content)

    client_class = httpx.Client

    def create_client(**kwargs):
        client_options.append(kwargs)
        return client_class(**kwargs, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(httpx, "Client", create_client)
    monkeypatch.setattr("voice_subtitle_translator.model_manager.time.sleep", sleeps.append)
    manager.download("download-test", on_status=statuses.append)
    assert len(requests) == len(client_options) == 3
    assert all(options["trust_env"] and options.get("verify", True)
               for options in client_options)
    assert sleeps == [1, 3]
    assert any("重试" in message for message in statuses)
    manager.verify("download-test")


def test_stream_disconnect_resumes_and_existing_model_is_never_requested(tmp_path, monkeypatch):
    manager, content = _manager(tmp_path)
    requests = []

    class BrokenStream(httpx.SyncByteStream):
        def __iter__(self):
            yield content[:6]
            raise httpx.ReadError("SSL EOF while reading")

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(200, stream=BrokenStream())
        assert request.headers["Range"] == "bytes=6-"
        return httpx.Response(206, content=content[6:], headers={
            "Content-Range": f"bytes 6-{len(content)-1}/{len(content)}",
        })

    client_class = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client_class(
        **kwargs, transport=httpx.MockTransport(handler)
    ))
    monkeypatch.setattr("voice_subtitle_translator.model_manager.time.sleep", lambda _: None)
    manager.download("download-test")
    assert len(requests) == 2
    target = manager.model_path("download-test") / "model.bin"
    before = target.stat().st_mtime_ns
    manager.download("download-test")
    assert len(requests) == 2  # Already valid: no new connection or overwrite.
    assert target.read_bytes() == content
    assert target.stat().st_mtime_ns == before


def test_exhausted_ssl_retries_keep_partial_and_permanent_http_errors_do_not_retry(
    tmp_path, monkeypatch,
):
    manager, content = _manager(tmp_path)
    partial = manager.paths.temp / "download-test-model.bin.part"
    partial.write_bytes(content[:6])
    requests = []
    status = [0]

    def handler(request):
        requests.append(request)
        if not status[0]:
            raise httpx.ConnectError("SSL EOF", request=request)
        return httpx.Response(status[0])

    client_class = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client_class(
        **kwargs, transport=httpx.MockTransport(handler)
    ))
    monkeypatch.setattr("voice_subtitle_translator.model_manager.time.sleep", lambda _: None)
    with pytest.raises(ModelUnavailableError, match="断点均保留"):
        manager.download("download-test")
    assert len(requests) == 3
    assert partial.read_bytes() == content[:6]
    requests.clear()
    status[0] = 404
    with pytest.raises(ModelUnavailableError):
        manager.download("download-test")
    assert len(requests) == 1
    assert partial.read_bytes() == content[:6]


def test_asr_small_files_use_pinned_raw_and_keep_resolve_fallback(tmp_path):
    from pathlib import Path

    manager = ModelManager(_paths(tmp_path), Path(__file__).parents[1] / "models/manifest.json")
    for model_id in ("anime-whisper-ct2-fp16", "qwen3-asr-ja-anime"):
        model = manager.models[model_id]
        artifact = model.artifacts[0]
        urls = _download_urls(model, artifact)
        assert urls[0].startswith("https://hf-mirror.com/")
        assert f"/raw/{model.descriptor.version}/" in urls[0]
        assert artifact.url in urls
        weights = next(a for a in model.artifacts if a.size_bytes > 100_000_000)
        assert all("/raw/" not in url for url in _download_urls(model, weights))
    qwen = manager.models["qwen3-asr-ja-anime"]
    tokenizer = next(a for a in qwen.artifacts if a.relative_path == "tokenizer.json")
    assert all("/raw/" not in url for url in _download_urls(qwen, tokenizer))


@pytest.mark.parametrize("old_pointer", [False, True])
def test_raw_lfs_pointer_never_pollutes_resume_and_old_pointer_is_quarantined(
    tmp_path, monkeypatch, old_pointer,
):
    manager, content = _manager(tmp_path)
    model = manager.models["download-test"]
    artifact = replace(
        model.artifacts[0], relative_path="model.json",
        url="https://huggingface.co/test/model/resolve/pinned/model.json",
    )
    manager.models["download-test"] = replace(model, artifacts=(artifact,))
    pointer = (b"version https://git-lfs.github.com/spec/v1\n"
               b"oid sha256:abcdef\nsize 26\n")
    partial = manager.paths.temp / "download-test-model.json.part"
    partial.write_bytes(pointer if old_pointer else content[:6])
    requests = []

    class PointerStream(httpx.SyncByteStream):
        def __iter__(self):
            yield pointer[:8]
            yield pointer[8:]

    def handler(request):
        requests.append(request)
        if "/raw/" in str(request.url):
            assert "Range" not in request.headers
            return httpx.Response(200, stream=PointerStream())
        if old_pointer:
            assert "Range" not in request.headers
            assert not partial.exists()
            return httpx.Response(200, content=content)
        assert partial.read_bytes() == content[:6]
        assert request.headers["Range"] == "bytes=6-"
        return httpx.Response(206, content=content[6:], headers={
            "Content-Range": f"bytes 6-{len(content)-1}/{len(content)}",
        })

    client_class = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client_class(
        **kwargs, transport=httpx.MockTransport(handler)
    ))
    manager.download("download-test")
    manager.verify("download-test")
    assert len(requests) == 2
    quarantined = list(manager.paths.temp.glob("*.invalid-lfs-pointer-*"))
    assert len(quarantined) == int(old_pointer)
    if quarantined:
        assert quarantined[0].read_bytes() == pointer


@pytest.mark.parametrize("restart_succeeds", [True, False])
def test_416_restarts_only_current_file_and_preserves_old_partial_until_success(
    tmp_path, monkeypatch, restart_succeeds,
):
    manager, content = _manager(tmp_path)
    partial = manager.paths.temp / "download-test-model.bin.part"
    partial.write_bytes(content[:6])
    requests = []

    def handler(request):
        requests.append(request)
        assert partial.read_bytes() == content[:6]
        if len(requests) == 1:
            assert request.headers["Range"] == "bytes=6-"
            return httpx.Response(416, headers={"Content-Range": "bytes */133"})
        assert "Range" not in request.headers
        return httpx.Response(200, content=content) if restart_succeeds else httpx.Response(503)

    client_class = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client_class(
        **kwargs, transport=httpx.MockTransport(handler)
    ))
    monkeypatch.setattr("voice_subtitle_translator.model_manager.time.sleep", lambda _: None)
    if restart_succeeds:
        manager.download("download-test")
        manager.verify("download-test")
        assert not partial.exists()
        assert len(requests) == 2
    else:
        with pytest.raises(ModelUnavailableError):
            manager.download("download-test")
        assert partial.read_bytes() == content[:6]
        assert len(requests) == 3


def test_complete_valid_partial_is_promoted_without_network(tmp_path, monkeypatch):
    manager, content = _manager(tmp_path)
    partial = manager.paths.temp / "download-test-model.bin.part"
    partial.write_bytes(content)

    def forbidden(**kwargs):
        raise AssertionError("Complete and valid partial must not be redownloaded")

    monkeypatch.setattr(httpx, "Client", forbidden)
    manager.download("download-test")
    manager.verify("download-test")
    assert not partial.exists()
