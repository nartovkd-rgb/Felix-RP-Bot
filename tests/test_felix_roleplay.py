import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from bot.ai_client import AITimeouts
from scripts.test_felix_roleplay import (
    EXPECTED_MODEL,
    TEST_MESSAGE,
    RoleplayCheckError,
    async_main,
    build_prompt,
    send_once,
)


ROOT = Path(__file__).resolve().parents[1]


class FelixRoleplayTests(unittest.IsolatedAsyncioTestCase):
    def test_prompt_uses_core_and_relevant_canon_only(self):
        prompt = build_prompt(ROOT / "character")
        system = prompt.messages[0]["content"]
        self.assertIn("FELIX CORE", system)
        self.assertIn("Самовосприятие", system)
        self.assertIn("Социальная подача", system)
        # Core may name the memory document, but the technical specification body
        # (for example its context-building and memory-table sections) is excluded.
        self.assertNotIn("### 8. Сборка контекста для каждого запроса", system)
        self.assertNotIn("memory_items", system)
        self.assertEqual(prompt.loaded_files, ("Felix_Core.md", "Felix_Canon.md"))
        self.assertEqual(prompt.messages[1], {"role": "user", "content": TEST_MESSAGE})
        self.assertGreater(prompt.estimated_input_tokens, 0)

    async def test_preview_does_not_create_client_or_send_request(self):
        output = io.StringIO()
        factory = Mock(side_effect=AssertionError("preview must not create AI client"))
        code = await async_main(
            ["--preview", "--character-dir", str(ROOT / "character")],
            environ={"AI_MODEL": EXPECTED_MODEL, "AI_API_BASE_URL": "https://example.invalid/v1", "AI_API_KEY": "secret-mock"},
            output=output,
            client_factory=factory,
        )
        self.assertEqual(code, 0)
        factory.assert_not_called()
        rendered = output.getvalue()
        self.assertIn("API request not sent", rendered)
        self.assertIn("Model: " + EXPECTED_MODEL, rendered)
        self.assertIn("System message characters:", rendered)
        self.assertIn(TEST_MESSAGE, rendered)
        self.assertNotIn("secret-mock", rendered)

    async def test_send_uses_one_mocked_completion(self):
        ai = SimpleNamespace(
            stream_complete=AsyncMock(return_value=SimpleNamespace(
                text="Разумеется. Впечатление — лишь приятный побочный эффект.",
                prompt_tokens=90, completion_tokens=14, total_tokens=104,
                time_to_first_chunk=0.4, elapsed=2.1)),
            close=AsyncMock(),
        )
        factory = Mock(return_value=ai)
        prompt = build_prompt(ROOT / "character")
        rendered = await send_once(prompt, api_key="mock-key", endpoint="https://mock.invalid/v1",
                                   model=EXPECTED_MODEL, timeouts=AITimeouts(read=180), client_factory=factory)
        factory.assert_called_once_with(test_mode=False, api_key="mock-key",
                                        base_url="https://mock.invalid/v1", model=EXPECTED_MODEL,
                                        timeouts=AITimeouts(read=180))
        ai.stream_complete.assert_awaited_once_with(prompt.messages, max_tokens=300)
        ai.close.assert_awaited_once()
        self.assertIn("Токены: prompt=90, completion=14, total=104", rendered)
        self.assertIn("Время до первого фрагмента: 0.400 с", rendered)
        self.assertIn("Общее время генерации: 2.100 с", rendered)

    async def test_send_rejects_missing_key_and_wrong_model_without_client(self):
        factory = Mock(side_effect=AssertionError("validation must happen before client creation"))
        prompt = build_prompt(ROOT / "character")
        with self.assertRaisesRegex(RoleplayCheckError, "AI_API_KEY"):
            await send_once(prompt, api_key=None, endpoint="https://mock.invalid/v1",
                            model=EXPECTED_MODEL, client_factory=factory)
        with self.assertRaisesRegex(RoleplayCheckError, EXPECTED_MODEL):
            await send_once(prompt, api_key="mock-key", endpoint="https://mock.invalid/v1",
                            model="other-model", client_factory=factory)
        factory.assert_not_called()

    def test_missing_character_file_is_reported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(RoleplayCheckError, "Felix_Core.md"):
                build_prompt(temp_dir)


if __name__ == "__main__":
    unittest.main()
