from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import httpx

from ..domain import ProviderCapabilities, TranslationItem, TranslationResult
from .common import build_translation_messages, parse_translation_response
from .nonverbal import translate_nonverbal
from .output_quality import has_excessive_repetition, translation_text_limit

logger = logging.getLogger(__name__)


class OfflineModeError(RuntimeError):
    pass


class ProviderRequestError(RuntimeError):
    """A provider error safe to display without exposing request headers."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ProviderTransientError(ProviderRequestError):
    """A timeout, disconnect, rate limit, or server failure that may succeed on retry."""


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    id: str = "openai-compatible"
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key: str = ""
    timeout_seconds: float = 120.0
    extra_headers: dict[str, str] = field(default_factory=dict)
    structured_output: bool = False
    offline: bool = False


class OpenAICompatibleProvider:
    def __init__(self, config: ProviderConfig, client: httpx.Client | None = None) -> None:
        self.config = config
        self.id = config.id
        self.capabilities = ProviderCapabilities(
            structured_output=config.structured_output,
            style_instructions=True,
            streaming=False,
            local=config.base_url.startswith(("http://127.0.0.1", "http://localhost")),
            usage_reporting=True,
        )
        headers = {"Content-Type": "application/json", **config.extra_headers}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        self._client = client or httpx.Client(
            base_url=config.base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(
                config.timeout_seconds,
                connect=min(15.0, config.timeout_seconds),
                write=min(30.0, config.timeout_seconds),
                pool=min(15.0, config.timeout_seconds),
            ),
            trust_env=False,
        )

    def translate(
        self,
        items: list[TranslationItem],
        *,
        target_language: str,
        model: str,
        context: str = "",
        glossary: list[tuple[str, str]] | None = None,
        style_instruction: str = "",
    ) -> list[TranslationResult]:
        if self.config.offline:
            raise OfflineModeError("离线模式禁止所有 HTTP 翻译请求，包括本地 HTTP 服务。")
        if not items:
            return []
        if self.config.id == "local-gguf":
            return self._translate_local_gguf(
                items,
                target_language=target_language,
                model=model,
                context=context,
                glossary=glossary or [],
                style_instruction=style_instruction,
            )
        messages = build_translation_messages(
            items,
            target_language=target_language,
            context=context,
            glossary=glossary or [],
            style_instruction=style_instruction,
        )
        body: dict = {"model": model, "messages": messages, "temperature": 0}
        if self.config.id == "deepseek":
            body["thinking"] = {"type": "disabled"}
        if self.config.structured_output or self.config.id == "deepseek":
            body["response_format"] = {"type": "json_object"}
        payload = self._post_chat(body)
        raw = payload["choices"][0]["message"]["content"]
        return parse_translation_response(raw, [item.segment_id for item in items])

    def _translate_local_gguf(
        self,
        items: list[TranslationItem],
        *,
        target_language: str,
        model: str,
        context: str,
        glossary: list[tuple[str, str]],
        style_instruction: str,
    ) -> list[TranslationResult]:
        """Use Sakura's plain-text contract and bind IDs in application code."""
        if "asmr-qwen3.5" in model.casefold():
            return self._translate_asmr_gguf(
                items, model=model, context=context, glossary=glossary,
                style_instruction=style_instruction,
            )
        results: list[TranslationResult] = []
        for item in items:
            nonverbal = translate_nonverbal(item.source_text)
            if nonverbal is not None:
                results.append(TranslationResult(item.segment_id, nonverbal))
                continue
            body = {
                "model": model,
                "messages": _build_local_gguf_messages(
                    item.source_text,
                    target_language=target_language,
                    context=context,
                    glossary=glossary,
                    style_instruction=style_instruction,
                ),
                "temperature": 0.1,
                "top_p": 0.3,
                "max_tokens": max(128, min(1024, len(item.source_text) * 3 + 128)),
            }
            payload = self._post_chat(body)
            try:
                raw = payload["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise ProviderRequestError("本地模型响应中没有译文文本。") from exc
            results.append(
                TranslationResult(
                    segment_id=item.segment_id,
                    translated_text=_plain_translation_text(raw),
                )
            )
        return results

    def _translate_asmr_gguf(
        self, items: list[TranslationItem], *, model: str, context: str,
        glossary: list[tuple[str, str]], style_instruction: str,
    ) -> list[TranslationResult]:
        """Use the fine-tune's JSON contract without allowing subtitle merging."""
        schema = {
            "type": "array", "minItems": 1, "maxItems": 1,
            "items": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "ids": {"type": "array", "items": {"type": "integer", "const": 1},
                            "minItems": 1, "maxItems": 1},
                    "text": {"type": "string", "minLength": 1},
                    "start": {"type": "integer", "const": 0},
                    "end": {"type": "integer", "const": 1},
                },
                "required": ["ids", "text", "start", "end"],
            },
        }
        instructions = (
            "将以下日语ASMR逐字稿翻译成简体中文，忠实保留原文信息和语气，不增删台词。\n"
            "每次只有一条字幕。只返回一个JSON数组项，ids必须为[1]，text只放译文。\n"
            "start=0和end=1是固定占位符，不是真实时间；禁止合并、拆分或新增条目。"
        )
        if context.strip():
            instructions += f"\n背景信息（不要翻译）：{context.strip()}"
        if style_instruction.strip():
            instructions += f"\n翻译风格（不能改变输出结构）：{style_instruction.strip()}"
        if glossary:
            instructions += "\n术语表：" + json.dumps(dict(glossary), ensure_ascii=False)
        results = []
        for item in items:
            nonverbal = translate_nonverbal(item.source_text)
            if nonverbal is not None:
                results.append(TranslationResult(item.segment_id, nonverbal))
                continue
            source = json.dumps(
                [{"id": 1, "text": item.source_text, "start": 0, "end": 1}],
                ensure_ascii=False,
            )
            text_limit = translation_text_limit(item.source_text)
            schema["items"]["properties"]["text"]["maxLength"] = text_limit
            budget = max(256, min(1024, len(item.source_text) * 3 + 192))
            reason = "响应格式不符合要求"
            for attempt in range(3):
                repair = (
                    "\n重试要求：只输出这一条完整JSON译文，不解释，不重复扩写原文。"
                    if attempt else ""
                )
                payload = self._post_chat({
                    "model": model,
                    "messages": [{"role": "user",
                                  "content": instructions + repair + "\n逐字稿：\n" + source}],
                    "temperature": (0.1, 0.6, 0.6)[attempt], "top_p": 0.8,
                    # The model author's pipeline uses modest repeat penalties
                    # and a warmer retry. Preserve actual source repetitions;
                    # never delete/shorten the returned text to hide a loop.
                    "repeat_penalty": 1.1,
                    "presence_penalty": (0.0, 0.6, 1.0)[attempt],
                    "repeat_last_n": 512,
                    "max_tokens": budget,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {"type": "json_schema", "json_schema": {
                        "name": "single_subtitle", "strict": True, "schema": schema,
                    }},
                })
                try:
                    translated = _asmr_translation_text(
                        payload, source_text=item.source_text, text_limit=text_limit,
                    )
                    break
                except ValueError as exc:
                    # Do not log source text or raw model output. Authentication
                    # and network failures from _post_chat are not format retries.
                    reason = str(exc)
                    logger.warning(
                        "Local ASMR response rejected: attempt=%s/3 source_chars=%s "
                        "max_tokens=%s text_limit=%s reason=%s",
                        attempt + 1, len(item.source_text), budget, text_limit, reason,
                    )
                    if attempt < 2:
                        budget = _asmr_retry_budget(budget, payload)
            else:
                raise ProviderRequestError(
                    f"ASMR 本地模型经过 3 次尝试仍未返回有效单条译文：{reason}。"
                    "拒绝合并、漏条或改动字幕时间轴；此前已完成译文保留。"
                )
            results.append(TranslationResult(item.segment_id, translated))
        return results

    def test_connection(self, *, text: str, model: str) -> str:
        """Send a small real request and return its plain-text response."""
        if self.config.offline:
            raise OfflineModeError("离线模式禁止所有 HTTP 翻译请求，包括接口测试。")
        body = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "请简洁回答用户的测试内容。这是连通性测试。",
                },
                {"role": "user", "content": text},
            ],
            "temperature": 0,
        }
        if self.config.id == "deepseek":
            body["thinking"] = {"type": "disabled"}
        payload = self._post_chat(body)
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderRequestError("接口返回成功，但响应中没有可显示的文本。") from exc
        if not isinstance(content, str) or not content.strip():
            raise ProviderRequestError("接口返回成功，但模型输出为空。")
        return content.strip()

    def _post_chat(self, body: dict) -> dict:
        try:
            response = self._client.post("/chat/completions", json=body)
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()[:2000]
            suffix = f"\n服务返回：{detail}" if detail else ""
            status_code = exc.response.status_code
            error_type = (
                ProviderTransientError
                if status_code in (408, 429) or status_code >= 500
                else ProviderRequestError
            )
            raise error_type(
                f"接口请求失败（HTTP {status_code}）。{suffix}",
                status_code=status_code,
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTransientError(
                f"接口请求超时（{self.config.timeout_seconds:g} 秒）。"
            ) from exc
        except (httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            raise ProviderTransientError(f"翻译接口连接中断：{exc}") from exc
        except httpx.RequestError as exc:
            raise ProviderRequestError(f"无法连接翻译接口：{exc}") from exc
        except ValueError as exc:
            raise ProviderRequestError("接口没有返回有效 JSON。") from exc
        if not isinstance(payload, dict):
            raise ProviderRequestError("接口返回的 JSON 不是对象。")
        return payload

    def close(self) -> None:
        self._client.close()


def _build_local_gguf_messages(
    source_text: str,
    *,
    target_language: str,
    context: str,
    glossary: list[tuple[str, str]],
    style_instruction: str,
) -> list[dict[str, str]]:
    system = (
        "你是一个轻小说和字幕翻译模型，可以流畅通顺地把日文翻译成简体中文，"
        "联系上下文正确使用人称代词，不擅自添加原文中没有的信息。"
        "只输出译文正文，不要解释，不要输出 JSON，不要复述原文。"
    )
    instructions = [f"目标语言：{target_language or '简体中文'}"]
    if context.strip():
        instructions.append(f"背景信息：{context.strip()}")
    if style_instruction.strip():
        instructions.append(f"翻译要求：{style_instruction.strip()}")
    if glossary:
        terms = "；".join(f"{source}→{target}" for source, target in glossary)
        instructions.append(f"术语表：{terms}")
    instructions.append("将下面的日文字幕翻译成简体中文，只输出这一条字幕的译文：")
    instructions.append(source_text)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(instructions)},
    ]


def _plain_translation_text(raw: object) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ProviderRequestError("本地模型输出为空。")
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    for prefix in ("译文：", "翻译：", "中文：", "译文:", "翻译:", "中文:"):
        if text.startswith(prefix):
            text = text[len(prefix) :].lstrip()
            break
    if not text:
        raise ProviderRequestError("本地模型输出为空。")
    return text


def _asmr_translation_text(
    payload: dict, *, source_text: str = "", text_limit: int | None = None,
) -> str:
    """Validate the complete single-item response before binding the real ID."""
    try:
        choice = payload["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("输出达到 token 上限，译文被截断")
        raw = choice["message"]["content"]
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("响应中缺少译文文本") from exc
    if isinstance(raw, str) and "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[1]
    try:
        rows = json.loads(_plain_translation_text(raw))
    except ProviderRequestError as exc:
        raise ValueError("译文为空") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError("译文 JSON 格式不完整或无效") from exc
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("返回条数不符，必须只有一条译文")
    ids = rows[0].get("ids")
    if ids != [1] or not isinstance(ids, list) or type(ids[0]) is not int:
        raise ValueError("返回字幕 ID 不符，不能合并或漏条")
    text = rows[0].get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("译文为空")
    text = text.strip()
    if text_limit is not None and len(text) >= text_limit:
        raise ValueError("译文达到字符保护上限，无法确认内容完整")
    if has_excessive_repetition(source_text, text):
        raise ValueError("译文出现超出原文的异常连续重复")
    # The model's start/end fields are placeholders, not subtitle timestamps.
    return text


def _asmr_retry_budget(previous: int, payload: dict) -> int:
    """Bound recovery output and leave room in the local 2048-token context."""
    budget = min(1024, previous * 2)
    usage = payload.get("usage")
    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    if type(prompt_tokens) is int and prompt_tokens > 0:
        available = 2048 - prompt_tokens - 128  # Includes the short repair reminder.
        if available < 64:
            raise ProviderRequestError("本地模型上下文剩余不足，请缩短提示词或背景信息后重试。")
        budget = min(budget, available)
    return budget


PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {"base_url": "https://api.deepseek.com"},
    "zhipu": {"base_url": "https://open.bigmodel.cn/api/paas/v4"},
    "ollama": {"base_url": "http://127.0.0.1:11434/v1"},
    "lm-studio": {"base_url": "http://127.0.0.1:1234/v1"},
}
