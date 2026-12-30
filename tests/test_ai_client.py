import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from openai import APIStatusError, AsyncOpenAI

from bot.ai_client import AIClient, AIUnavailableError, AITimeouts, AI_MAX_RETRIES


def completion(text="Mock answer", prompt=7, completion=3, total=10):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total),
    )


class AIClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_sdk_retries_429_then_succeeds(self):
        statuses = iter((429, 200))
        attempts = []

        def respond(request):
            attempts.append(request)
            status = next(statuses)
            if status == 429:
                return httpx.Response(status, headers={"retry-after-ms": "1"}, json={"error": {"message": "busy"}})
            return httpx.Response(status, json={"choices": [{"message": {"content": "ok"}}], "usage": {}})

        transport = httpx.MockTransport(respond)
        http = httpx.AsyncClient(transport=transport)
        sdk = AsyncOpenAI(api_key="mock-key", base_url="https://mock.invalid/v1", http_client=http,
                          max_retries=AI_MAX_RETRIES)
        ai = AIClient(test_mode=False, model="qwen-test", client=sdk)
        try:
            self.assertEqual(await asyncio.wait_for(ai.reply([{"role": "user", "content": "private"}]), 8), "ok")
            self.assertEqual(len(attempts), 2)
        finally:
            await ai.close()

    async def test_sdk_retries_503_then_succeeds(self):
        attempts = []

        def respond(request):
            attempts.append(request)
            if len(attempts) == 1:
                return httpx.Response(503, headers={"retry-after-ms": "1"}, json={"error": {"message": "busy"}})
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {}})

        http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        sdk = AsyncOpenAI(api_key="mock-key", base_url="https://mock.invalid/v1", http_client=http,
                          max_retries=AI_MAX_RETRIES)
        ai = AIClient(test_mode=False, model="qwen-test", client=sdk)
        try:
            self.assertEqual(await asyncio.wait_for(ai.reply([{"role": "user", "content": "private"}]), 8), "ok")
            self.assertEqual(len(attempts), 2)
        finally:
            await ai.close()

    async def test_sdk_stops_after_all_attempts_fail(self):
        attempts = []

        def respond(request):
            attempts.append(request)
            return httpx.Response(503, headers={"retry-after-ms": "1"}, json={"error": {"message": "busy"}})

        http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        sdk = AsyncOpenAI(api_key="mock-key", base_url="https://mock.invalid/v1", http_client=http,
                          max_retries=AI_MAX_RETRIES)
        ai = AIClient(test_mode=False, model="qwen-test", client=sdk)
        try:
            with self.assertRaises(AIUnavailableError) as raised:
                await asyncio.wait_for(ai.stream_complete([{"role": "user", "content": "private"}]), 8)
            self.assertEqual(raised.exception.category, "server")
            self.assertEqual(len(attempts), AI_MAX_RETRIES + 1)
        finally:
            await ai.close()

    def test_timeout_dimensions_are_independent(self):
        timeouts = AITimeouts(connect=20, read=180, write=30, pool=20).as_httpx_timeout()
        self.assertEqual((timeouts.connect, timeouts.read, timeouts.write, timeouts.pool), (20, 180, 30, 20))

    async def test_real_client_creation_uses_configured_values(self):
        fake = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=completion()))),
            models=SimpleNamespace(list=AsyncMock(return_value=SimpleNamespace(data=[SimpleNamespace(id="qwen-test")]))),
            close=AsyncMock(),
        )
        ai = AIClient(test_mode=False, api_key="mock-key", base_url="https://mock.invalid/v1",
                      model="qwen-test", client=fake)
        self.assertIs(ai._client, fake)
        result = await ai.complete([{"role": "user", "content": "hello"}])
        self.assertEqual(result.text, "Mock answer")
        self.assertEqual((result.prompt_tokens, result.completion_tokens, result.total_tokens), (7, 3, 10))
        fake.chat.completions.create.assert_awaited_once_with(
            model="qwen-test", messages=[{"role": "user", "content": "hello"}])
        self.assertEqual(await ai.list_models(), ["qwen-test"])

    async def test_provider_error_is_sanitized(self):
        create = AsyncMock(side_effect=RuntimeError("sensitive response text"))
        fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        ai = AIClient(test_mode=False, model="mock", client=fake)
        with self.assertRaises(AIUnavailableError) as raised:
            await ai.reply([{"role": "user", "content": "private"}])
        self.assertEqual(raised.exception.category, "unknown")
        self.assertNotIn("sensitive", str(raised.exception))

    async def test_test_mode_never_calls_client_or_network(self):
        fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())))
        ai = AIClient(test_mode=True, client=fake)
        self.assertTrue(await ai.reply([]))
        self.assertEqual(await ai.list_models(), [])
        fake.chat.completions.create.assert_not_awaited()


def stream_chunk(text=None, usage=None):
    choices = [] if text is None else [SimpleNamespace(delta=SimpleNamespace(content=text))]
    return SimpleNamespace(choices=choices, usage=usage)


class FakeStream:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.close = AsyncMock()

    def __aiter__(self):
        async def generate():
            for chunk in self.chunks:
                yield chunk
        return generate()


class AIStreamingTests(unittest.IsolatedAsyncioTestCase):
    async def _client(self, stream):
        create = AsyncMock(return_value=stream)
        fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        return AIClient(test_mode=False, model="qwen3-32b", client=fake), create

    async def test_stream_joins_multiple_fragments_and_captures_usage(self):
        usage = SimpleNamespace(prompt_tokens=21, completion_tokens=5, total_tokens=26)
        stream = FakeStream([stream_chunk("Привет, "), stream_chunk("Феликс."), stream_chunk(usage=usage)])
        client, create = await self._client(stream)
        result = await client.stream_complete([{"role": "user", "content": "Hi"}], max_tokens=300)
        self.assertEqual(result.text, "Привет, Феликс.")
        self.assertEqual((result.prompt_tokens, result.completion_tokens, result.total_tokens), (21, 5, 26))
        self.assertIsNotNone(result.time_to_first_chunk)
        self.assertGreaterEqual(result.elapsed, result.time_to_first_chunk)
        create.assert_awaited_once()
        kwargs = create.await_args.kwargs
        self.assertTrue(kwargs["stream"])
        self.assertEqual(kwargs["stream_options"], {"include_usage": True})
        self.assertEqual(kwargs["max_tokens"], 300)
        stream.close.assert_awaited_once()

    async def test_empty_stream_fails_and_closes(self):
        stream = FakeStream([])
        client, create = await self._client(stream)
        with self.assertRaises(AIUnavailableError) as raised:
            await client.stream_complete([])
        self.assertEqual(raised.exception.category, "empty_stream")
        create.assert_awaited_once()
        stream.close.assert_awaited_once()

    async def test_timeout_is_reported_without_retry(self):
        create = AsyncMock(side_effect=asyncio.TimeoutError())
        fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        client = AIClient(test_mode=False, client=fake)
        with self.assertRaises(AIUnavailableError) as raised:
            await client.stream_complete([])
        self.assertEqual(raised.exception.category, "timeout")
        create.assert_awaited_once()

    async def test_connection_drop_is_reported_without_retry(self):
        create = AsyncMock(side_effect=httpx.RemoteProtocolError("mock disconnect"))
        fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        client = AIClient(test_mode=False, client=fake)
        with self.assertRaises(AIUnavailableError) as raised:
            await client.stream_complete([])
        self.assertEqual(raised.exception.category, "connection")
        create.assert_awaited_once()

    async def test_stream_unsupported_is_explicit_and_never_falls_back(self):
        response = httpx.Response(400, request=httpx.Request("POST", "https://mock.invalid/v1/chat/completions"))
        error = APIStatusError("mock rejected stream", response=response, body={})
        create = AsyncMock(side_effect=error)
        fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock())
        client = AIClient(test_mode=False, client=fake)
        with self.assertRaises(AIUnavailableError) as raised:
            await client.stream_complete([])
        self.assertEqual(raised.exception.category, "streaming_unsupported")
        self.assertIn("no fallback request", str(raised.exception))
        create.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
