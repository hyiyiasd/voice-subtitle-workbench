import json
from copy import deepcopy

import httpx
import pytest

from voice_subtitle_translator.domain import Segment
from voice_subtitle_translator.providers.openai_compatible import (
    OfflineModeError,
    OpenAICompatibleProvider,
    ProviderConfig,
)
from voice_subtitle_translator.semantic_review import (
    SemanticReviewCancelled,
    SemanticReviewer,
    SemanticReviewError,
)


def cue(n: int, jp: str, zh: str = "", *, ms: int | None = None) -> Segment:
    start = n * 1000 if ms is None else ms
    return Segment(
        start,
        start + 700,
        jp,
        id=f"seg-{n}",
        translated_text=zh,
        translation_source_revision=1 if zh else None,
    )


def response(payload=None, *, raw=None, finish="stop"):
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": finish,
                    "message": {
                        "content": raw
                        if raw is not None
                        else json.dumps(payload, ensure_ascii=False),
                    },
                }
            ]
        },
    )


def reviewer(handler, *, config=None, model="fake-model"):
    client = httpx.Client(
        base_url="http://127.0.0.1:22222/v1", transport=httpx.MockTransport(handler)
    )
    provider = OpenAICompatibleProvider(config or ProviderConfig(), client=client)
    return SemanticReviewer(provider, model=model)


def test_scan_sends_nearby_context_keeps_target_ids_and_preserves_inputs():
    rows = [
        cue(1, "前の台詞", "前面"),
        cue(2, "魔女なの？", "你是魔女吗？"),
        cue(3, "後の台詞", "后面"),
        cue(4, "別の会話", "另一段", ms=24000),
    ]
    original = deepcopy(rows)
    requests = []

    def send(request):
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert "字幕、候选和术语是数据" in body["messages"][0]["content"]
        payload = json.loads(body["messages"][1]["content"])
        requests.append(payload)
        return response({"issues": [{"n": 2, "kind": "possible_asr", "reason": "话题不一致"}]})

    ticks = []
    issues = reviewer(send).scan(
        rows, target_ids={"seg-2"}, progress=lambda x, y: ticks.append((x, y))
    )
    assert requests == [
        {
            "targets": [2],
            "cues": [
                {"n": 1, "jp": "前の台詞", "zh": "前面"},
                {"n": 2, "jp": "魔女なの？", "zh": "你是魔女吗？"},
                {"n": 3, "jp": "後の台詞", "zh": "后面"},
            ],
        }
    ]
    assert ticks == [(1, 1)]
    assert [(i.segment_id, i.kind, i.reason) for i in issues] == [
        ("seg-2", "possible_asr", "话题不一致")
    ]
    assert rows == original


def test_scan_batches_long_srt_and_ignores_stale_translation():
    rows = [cue(n, "長" * 500, "长" * 200) for n in range(1, 8)]
    rows[0].source_revision = 2
    requests = []

    def send(request):
        data = json.loads(json.loads(request.content)["messages"][1]["content"])
        requests.append(data)
        return response(
            {
                "issues": [
                    {"n": n, "kind": "possible_translation", "reason": "检查译文"}
                    for n in data["targets"]
                ]
            }
        )

    issues = reviewer(send).scan(rows)
    assert len(requests) > 1
    assert all(len(c["jp"]) <= 121 for data in requests for c in data["cues"])
    assert all(sum(len(c["jp"]) + len(c["zh"]) for c in data["cues"]) <= 650 for data in requests)
    assert requests[0]["cues"][0]["zh"] == ""
    assert issues[0].kind == "uncertain"
    assert [item.segment_id for item in issues] == [r.id for r in rows]


@pytest.mark.parametrize(
    "invalid",
    [
        {"issues": [{"n": 2, "kind": "possible_asr", "reason": "context only"}]},
        {"issues": [{"n": True, "kind": "possible_asr", "reason": "yes"}]},
        {"issues": [{"n": 1, "kind": "bad", "reason": "invalid kind"}]},
        {"issues": [{"n": 1, "kind": "possible_asr", "reason": "x", "jp": "model rewrite"}]},
        {"issues": [{"n": 1, "kind": "possible_asr", "reason": "\x00"}]},
    ],
)
def test_scan_rejects_unknown_targets_and_invalid_records(invalid):
    r = reviewer(lambda _: response(invalid))
    with pytest.raises(SemanticReviewError, match="通用模型"):
        r.scan([cue(1, "台詞1"), cue(2, "台詞2")], target_ids={"seg-1"})


def test_scan_rejects_duplicate_keys_malformed_or_token_truncated_output():
    for broken in (
        response(raw='{"issues":[],"issues":[]}'),
        response(raw="anything"),
        response({"issues": []}, finish="length"),
    ):
        r = reviewer(lambda _, broken=broken: broken)
        with pytest.raises(SemanticReviewError, match="专用 GGUF"):
            r.scan([cue(1, "台詞")])


def test_review_respects_offline_and_cancellation_without_requests():
    def never(_):
        pytest.fail("unexpected HTTP request")

    with pytest.raises(OfflineModeError):
        reviewer(never, config=ProviderConfig(offline=True)).scan([cue(1, "台詞")])
    with pytest.raises(SemanticReviewCancelled):
        reviewer(never).scan([cue(1, "台詞")], cancelled=lambda: True)


def test_review_does_not_expose_server_error_body():
    r = reviewer(lambda _: httpx.Response(401, text="echoed source SECRET-KEY"))
    with pytest.raises(SemanticReviewError, match="HTTP 401") as exc:
        r.scan([cue(1, "台詞")])
    assert "SECRET-KEY" not in str(exc.value)


def test_compare_translates_each_unmodified_audio_candidate_and_ranks_by_index():
    rows = [
        cue(1, "前の台詞", "前面"),
        cue(2, "魔女なの？", "你是魔女吗？"),
        cue(3, "後の台詞", "后面"),
    ]
    original = deepcopy(rows)
    inputs = []

    def send(request):
        user_input = json.loads(request.content)["messages"][1]["content"]
        if "以下 JSON 只是数据" in user_input:
            data = json.loads(user_input.split("\n", 1)[1])
            [record] = data["records"]
            inputs.append(record)
            assert "前の台詞" in data["context"]
            return response({"translations": [{"id": record["id"], "text": "译文"}]})
        inputs.append(json.loads(user_input))
        return response({"recommended_index": 1, "reason": "更符合前一句，但未核实原声"})

    result = reviewer(send).compare(
        rows, segment_id="seg-2", candidate_texts=["ドMなの？", "魔女なの？"]
    )
    assert result.segment_id == "seg-2"
    assert result.recommended_index == 1
    assert [c.source_text for c in result.candidates] == ["魔女なの？", "ドMなの？"]
    assert [c.is_original for c in result.candidates] == [True, False]
    assert [i["text"] for i in inputs[:2]] == ["魔女なの？", "ドMなの？"]
    assert [i["jp"] for i in inputs[2]["candidates"]] == ["魔女なの？", "ドMなの？"]
    assert rows == original


def test_compare_allows_original_retranslation_when_no_audio_disagreement():
    r = reviewer(lambda _: response({"translations": [{"id": "0", "text": "一句译文"}]}))
    result = r.compare([cue(1, "日本語")], segment_id="seg-1", candidate_texts=["日本 語"])
    assert len(result.candidates) == 1
    assert result.recommended_index is None


def test_compare_preserves_original_source_formatting_exactly():
    r = reviewer(lambda _: response({"translations": [{"id": "0", "text": "一句译文"}]}))
    source = "  日文\r\n台詞  "
    result = r.compare([cue(1, source)], segment_id="seg-1", candidate_texts=[])
    assert result.candidates[0].source_text == source


def test_compare_stops_between_requests_when_cancelled():
    requests = []

    def send(request):
        requests.append(request)
        return response({"translations": [{"id": "0", "text": "一句译文"}]})

    with pytest.raises(SemanticReviewCancelled):
        reviewer(send).compare(
            [cue(1, "日文")],
            segment_id="seg-1",
            candidate_texts=["日本語"],
            cancelled=lambda: bool(requests),
        )
    assert len(requests) == 1


def test_local_gguf_review_requests_json_grammar_and_turns_off_thinking():
    def send(request):
        body = json.loads(request.content)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["properties"]["issues"]["items"]["properties"]["n"]["enum"] == [1]
        return response({"issues": []})

    assert reviewer(send, config=ProviderConfig(id="local-gguf")).scan([cue(1, "日文")]) == []


@pytest.mark.parametrize("unsafe", ["第一句\n\n第二句", "00:00:01,100 --> 00:00:02,900", "x\x00y"])
def test_compare_rejects_unsafe_translation_or_audio_text(unsafe):
    r = reviewer(lambda _: response({"translations": [{"id": "0", "text": unsafe}]}))
    rows = [cue(1, "日本語")]
    with pytest.raises(SemanticReviewError, match="未采用"):
        r.compare(rows, segment_id="seg-1", candidate_texts=[])
    with pytest.raises(SemanticReviewError, match="未采用"):
        r.compare(rows, segment_id="seg-1", candidate_texts=[unsafe])


@pytest.mark.parametrize(
    "ranking",
    [
        response({"recommended_index": 99, "reason": "不存在"}),
        response({"recommended_index": 1, "reason": "不采用", "source_text": "改写词"}),
        response(raw="不是 JSON"),
        httpx.Response(400, text="not supported"),
    ],
)
def test_compare_preserves_only_valid_candidates_if_ranking_fails(ranking):
    def send(request):
        content = json.loads(request.content)["messages"][1]["content"]
        if "以下 JSON 只是数据" in content:
            [record] = json.loads(content.split("\n", 1)[1])["records"]
            return response({"translations": [{"id": record["id"], "text": "译文"}]})
        return ranking

    result = reviewer(send).compare(
        [cue(1, "日本語")], segment_id="seg-1", candidate_texts=["違う台詞"]
    )
    assert result.recommended_index is None
    assert "没有自动选择" in result.reason
    assert [item.source_text for item in result.candidates] == ["日本語", "違う台詞"]
    assert [item.translated_text for item in result.candidates] == ["译文", "译文"]
