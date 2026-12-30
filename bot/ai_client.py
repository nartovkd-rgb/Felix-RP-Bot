from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

log = logging.getLogger(__name__)
AI_MAX_RETRIES = 2


class AIUnavailableError(Exception):
    """Provider request failed; category is safe to show in diagnostics."""

    def __init__(self, message: str, *, category: str = "unavailable"):
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class AITimeouts:
    connect: float = 20.0
    read: float = 180.0
    write: float = 30.0
    pool: float = 20.0

    def as_httpx_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(connect=self.connect, read=self.read, write=self.write, pool=self.pool)


@dataclass(frozen=True)
class AIResult:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class AIStreamResult(AIResult):
    time_to_first_chunk: float | None = None
    elapsed: float = 0.0


class AIClient:
    def __init__(self, *, test_mode: bool, api_key: str | None = None,
                 base_url: str | None = None, model: str | None = None,
                 timeouts: AITimeouts | None = None, timeout: float | None = None, client=None):
        self.test_mode = test_mode
        self.model = model
        if timeout is not None:
            timeouts = AITimeouts(connect=timeout, read=timeout, write=timeout, pool=timeout)
        self.timeouts = timeouts or AITimeouts()
        self._client = None if test_mode else (client or AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self.timeouts.as_httpx_timeout(),
            max_retries=AI_MAX_RETRIES,
        ))
        self._test_replies = (
            "Ну? Я слушаю.",
            "Продолжай. Постарайся меня заинтересовать.",
            "Любопытно. И что дальше?",
        )
        self._test_index = 0

    async def reply(self, messages: list[dict[str, str]]) -> str:
        return (await self.complete(messages)).text

    async def complete(self, messages: list[dict[str, str]], *, max_tokens: int | None = None) -> AIResult:
        if self.test_mode:
            reply = self._test_replies[self._test_index % len(self._test_replies)]
            self._test_index += 1
            return AIResult(text=reply)
        kwargs = {"model": self.model, "messages": messages}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        try:
            log.debug("AI request started operation=complete model=%s", self.model)
            response = await self._client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            if not content or not content.strip():
                raise AIUnavailableError("Provider returned an empty response", category="empty_response")
            return self._result(content, getattr(response, "usage", None))
        except AIUnavailableError:
            raise
        except Exception as exc:
            translated = self._translate_error(exc)
            log.error("AI request failed operation=complete model=%s category=%s", self.model, translated.category)
            raise translated from exc

    async def stream_complete(self, messages: list[dict[str, str]], *, max_tokens: int | None = None) -> AIStreamResult:
        if self.test_mode:
            result = await self.complete(messages, max_tokens=max_tokens)
            return AIStreamResult(text=result.text)

        kwargs = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        started = time.perf_counter()
        first_chunk: float | None = None
        pieces: list[str] = []
        usage = None
        stream = None
        try:
            log.debug("AI request started operation=stream model=%s", self.model)
            stream = await self._client.chat.completions.create(**kwargs)
            async for event in stream:
                event_usage = getattr(event, "usage", None)
                if event_usage is not None:
                    usage = event_usage
                for choice in getattr(event, "choices", ()) or ():
                    delta = getattr(choice, "delta", None)
                    content = getattr(delta, "content", None) if delta is not None else None
                    if isinstance(content, str) and content:
                        if first_chunk is None:
                            first_chunk = time.perf_counter() - started
                        pieces.append(content)
            text = "".join(pieces)
            if not text.strip():
                raise AIUnavailableError("Streaming completed without text", category="empty_stream")
            base = self._result(text, usage)
            return AIStreamResult(
                text=base.text,
                prompt_tokens=base.prompt_tokens,
                completion_tokens=base.completion_tokens,
                total_tokens=base.total_tokens,
                time_to_first_chunk=first_chunk,
                elapsed=time.perf_counter() - started,
            )
        except AIUnavailableError:
            raise
        except Exception as exc:
            translated = self._translate_error(exc, streaming=True)
            log.error("AI request failed operation=stream model=%s category=%s", self.model, translated.category)
            raise translated from exc
        finally:
            if stream is not None:
                close = getattr(stream, "close", None)
                if close is not None:
                    try:
                        await close()
                    except Exception:
                        # Preserve the original result/error; the SDK stream is already ending.
                        pass

    async def list_models(self) -> list[str]:
        if self.test_mode:
            return []
        try:
            log.debug("AI request started operation=list_models")
            response = await self._client.models.list()
            return [item.id for item in response.data]
        except Exception as exc:
            translated = self._translate_error(exc)
            log.error("AI request failed operation=list_models category=%s", translated.category)
            raise translated from exc

    @staticmethod
    def _result(content: str, usage) -> AIResult:
        return AIResult(
            text=content.strip(),
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
        )

    @staticmethod
    def _translate_error(exc: Exception, *, streaming: bool = False) -> AIUnavailableError:
        if isinstance(exc, (APITimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
            return AIUnavailableError("API request timed out", category="timeout")
        if isinstance(exc, httpx.TransportError):
            return AIUnavailableError("API connection was interrupted", category="connection")
        if isinstance(exc, AuthenticationError):
            return AIUnavailableError("API authentication failed; check AI_API_KEY", category="authentication")
        if isinstance(exc, RateLimitError):
            return AIUnavailableError("API rate limit reached", category="rate_limit")
        if isinstance(exc, APIConnectionError):
            return AIUnavailableError("API connection was interrupted", category="connection")
        if isinstance(exc, APIStatusError):
            if streaming and exc.status_code in {400, 404, 422}:
                return AIUnavailableError(
                    f"Streaming is unsupported or rejected by this endpoint/model (HTTP {exc.status_code}); no fallback request was sent",
                    category="streaming_unsupported",
                )
            if exc.status_code == 402:
                return AIUnavailableError("API reported insufficient balance or payment required", category="billing")
            if exc.status_code == 403:
                return AIUnavailableError("API rejected access; check key permissions or account status", category="forbidden")
            if exc.status_code >= 500:
                return AIUnavailableError("API server is temporarily unavailable", category="server")
            return AIUnavailableError(f"API returned HTTP {exc.status_code}", category="http_error")
        if isinstance(exc, (ConnectionError, OSError)):
            return AIUnavailableError("API connection was interrupted", category="connection")
        return AIUnavailableError("AI provider request failed", category="unknown")

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
