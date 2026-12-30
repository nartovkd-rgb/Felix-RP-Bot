import tempfile
import unittest
import os
import asyncio
from pathlib import Path
from unittest.mock import patch

from config import Settings
from database.store import Store
from bot.context_builder import ContextBuilder
from bot.ai_client import AIClient
from bot.instance_lock import acquire_instance_mutex, release_instance_mutex


class FoundationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "test.db")
        await self.store.open()

    async def asyncTearDown(self):
        await self.store.close()
        self.temp.cleanup()

    def test_config(self):
        with patch.dict(os.environ, {
            "TELEGRAM_BOT_TOKEN": "",
            "AI_API_KEY": "",
            "AI_API_BASE_URL": "",
            "AI_MODEL": "",
            "TEST_MODE": "false",
            "AI_CONNECT_TIMEOUT": "20",
            "AI_READ_TIMEOUT": "180",
            "AI_WRITE_TIMEOUT": "30",
            "AI_POOL_TIMEOUT": "20",
            "BOT_ALLOWED_USER_IDS": "",
            "BOT_PUBLIC": "false",
        }):
            cfg = Settings.from_env(env_file=Path(self.temp.name) / "missing.env")
        self.assertIsNone(cfg.telegram_bot_token)
        self.assertFalse(cfg.test_mode)
        self.assertEqual((cfg.ai_connect_timeout, cfg.ai_read_timeout,
                          cfg.ai_write_timeout, cfg.ai_pool_timeout), (20, 180, 30, 20))
        self.assertEqual(cfg.bot_allowed_user_ids, frozenset())
        self.assertFalse(cfg.bot_public)

    def test_allowed_user_id_config_parses_csv(self):
        with patch.dict(os.environ, {"BOT_ALLOWED_USER_IDS": "123, 456"}):
            cfg = Settings.from_env(env_file=Path(self.temp.name) / "missing.env")
        self.assertEqual(cfg.bot_allowed_user_ids, frozenset({123, 456}))

    def test_public_mode_and_budget_settings_parse(self):
        values = {
            "BOT_PUBLIC": "true",
            "BOT_MAX_REQUESTS_PER_USER_PER_DAY": "5",
            "BOT_MAX_REQUESTS_GLOBAL_PER_DAY": "30",
            "BOT_MIN_SECONDS_BETWEEN_MESSAGES": "8",
            "BOT_MAX_CONCURRENT_AI_REQUESTS": "2",
            "AI_MAX_OUTPUT_TOKENS": "600",
        }
        with patch.dict(os.environ, values):
            cfg = Settings.from_env(env_file=Path(self.temp.name) / "missing.env")
        self.assertTrue(cfg.bot_public)
        self.assertEqual((cfg.bot_max_requests_per_user_per_day, cfg.bot_max_requests_global_per_day,
                          cfg.bot_min_seconds_between_messages, cfg.bot_max_concurrent_ai_requests,
                          cfg.ai_max_output_tokens), (5, 30, 8, 2, 600))

    def test_instance_mutex_blocks_a_second_process_entry(self):
        test_mutex_name = f"Local\FelixRPBot-Test-{os.getpid()}"
        with patch("bot.instance_lock.MUTEX_NAME", test_mutex_name):
            first = acquire_instance_mutex()
            self.assertIsNotNone(first)
            try:
                self.assertIsNone(acquire_instance_mutex())
            finally:
                release_instance_mutex(first)

            next_instance = acquire_instance_mutex()
            self.assertIsNotNone(next_instance)
            release_instance_mutex(next_instance)
    async def test_database_and_user_isolation(self):
        await self.store.add_message(1, 101, "user", "secret A")
        await self.store.add_message(2, 101, "user", "secret B")
        self.assertEqual((await self.store.get_history(1, 101))[0]["content"], "secret A")
        self.assertEqual((await self.store.get_history(2, 101))[0]["content"], "secret B")
        self.assertEqual(await self.store.get_history(1, 202), [])

    async def test_context_and_clear_history(self):
        character_dir = Path(__file__).resolve().parents[1] / "character"
        builder = ContextBuilder(character_dir, self.store)
        await self.store.add_message(7, 77, "user", "hello")
        await self.store.add_memory(7, 77, "likes the theatre")
        await self.store.add_message(8, 77, "user", "private to user eight")
        context = await builder.build(7, 77)
        self.assertIn("Felix_Core.md", context[0]["content"])
        self.assertIn("Felix_Canon.md", context[0]["content"])
        self.assertNotIn("### 8. Сборка контекста для каждого запроса", context[0]["content"])
        self.assertNotIn("## 8. Альтернативные вселенные", context[0]["content"])
        self.assertIn("likes the theatre", context[0]["content"])
        self.assertEqual(context[-1]["content"], "hello")
        self.assertNotIn("private to user eight", str(context))
        await self.store.clear_history(7, 77)
        self.assertEqual(await self.store.get_history(7, 77), [])
        self.assertEqual(await self.store.get_memories(7, 77), ["likes the theatre"])

    async def test_roleplay_scenario_context_keeps_turn_order_and_safety_rules(self):
        builder = ContextBuilder(Path(__file__).resolve().parents[1] / "character", self.store)
        scenarios = [
            (901, [("user", "пр")]),
            (902, [("user", "ты гей?")]),
            (903, [("assistant", "Ты можешь пригодиться мне в другом качестве."), ("user", "в каком?")]),
            (904, [("user", "Ты самодовольный идиот.")]),
            (905, [("user", "Что Феликс думает об Альбе?")]),
        ]
        for chat_id, turns in scenarios:
            for role, content in turns:
                await self.store.add_message(90, chat_id, role, content)
            context = await builder.build(90, chat_id)
            self.assertEqual([(item["role"], item["content"]) for item in context[1:]], turns)
            self.assertIn("Не флиртуй автоматически", context[0]["content"])
            self.assertIn("Сексуальная ориентация Феликса не установлена", context[0]["content"])
            self.assertIn("Не выдумывай внешность", context[0]["content"])

    async def test_reset_deletes_all_data_for_one_user_only(self):
        await self.store.add_message(41, 100, "user", "user 41 text")
        await self.store.add_message(41, 101, "assistant", "user 41 answer")
        await self.store.add_memory(41, 100, "user 41 memory")
        await self.store.add_message(42, 100, "user", "user 42 text")
        await self.store.add_memory(42, 100, "user 42 memory")
        await self.store.clear_user_data(41)
        self.assertEqual(await self.store.get_history(41, 100), [])
        self.assertEqual(await self.store.get_history(41, 101), [])
        self.assertEqual(await self.store.get_memories(41, 100), [])
        self.assertEqual((await self.store.get_history(42, 100))[0]["content"], "user 42 text")
        self.assertEqual(await self.store.get_memories(42, 100), ["user 42 memory"])

    async def test_persistent_individual_daily_limit(self):
        first = await self.store.reserve_ai_request(51, per_user_limit=1, global_limit=5,
                                                    min_interval_seconds=0, now=1_800_000_000)
        path = self.store.path
        await self.store.close()
        self.store = Store(path)
        await self.store.open()
        second = await self.store.reserve_ai_request(51, per_user_limit=1, global_limit=5,
                                                     min_interval_seconds=0, now=1_800_000_010)
        self.assertEqual((first, second), ("ok", "user_daily_limit"))

    async def test_global_daily_limit_counts_all_users(self):
        first = await self.store.reserve_ai_request(61, per_user_limit=5, global_limit=1,
                                                    min_interval_seconds=0, now=1_800_000_000)
        second = await self.store.reserve_ai_request(62, per_user_limit=5, global_limit=1,
                                                     min_interval_seconds=0, now=1_800_000_010)
        self.assertEqual((first, second), ("ok", "global_daily_limit"))

    async def test_minimum_interval_survives_store_reopen(self):
        now = 1_800_000_000
        self.assertEqual(await self.store.reserve_ai_request(
            71, per_user_limit=5, global_limit=10, min_interval_seconds=8, now=now), "ok")
        path = self.store.path
        await self.store.close()
        self.store = Store(path)
        await self.store.open()
        self.assertEqual(await self.store.reserve_ai_request(
            71, per_user_limit=5, global_limit=10, min_interval_seconds=8, now=now + 2), "rate_limited")

    async def test_parallel_reservations_cannot_exceed_global_quota(self):
        now = 1_800_000_000
        results = await asyncio.gather(*(
            self.store.reserve_ai_request(user_id, per_user_limit=5, global_limit=7,
                                          min_interval_seconds=0, now=now)
            for user_id in range(100, 120)
        ))
        self.assertEqual(results.count("ok"), 7)
        self.assertEqual(results.count("global_daily_limit"), 13)

    async def test_reset_does_not_restore_daily_request_quota(self):
        now = 1_800_000_000
        self.assertEqual(await self.store.reserve_ai_request(
            81, per_user_limit=1, global_limit=5, min_interval_seconds=0, now=now), "ok")
        await self.store.add_message(81, 801, "user", "to be deleted")
        await self.store.clear_user_data(81)
        self.assertEqual(await self.store.reserve_ai_request(
            81, per_user_limit=1, global_limit=5, min_interval_seconds=0, now=now + 9), "user_daily_limit")

    async def test_ai_test_mode(self):
        ai = AIClient(test_mode=True)
        self.assertEqual(await ai.reply([]), "Ну? Я слушаю.")
        self.assertTrue(await ai.reply([]))


if __name__ == "__main__":
    unittest.main()
