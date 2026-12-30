import asyncio
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError
from aiogram.methods import SendMessage

from bot.outbox_sender import OutboxSender
from database.store import Store


class MockBot:
    def __init__(self, *, failure=None):
        self.failure = failure
        self.sent = []
        self.delivered = asyncio.Event()

    async def send_message(self, *, chat_id, text):
        if self.failure is not None:
            raise self.failure
        self.sent.append((chat_id, text))
        self.delivered.set()
        return SimpleNamespace(message_id=500 + len(self.sent))


class OutboxTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "outbox.db"
        self.store = Store(self.path)
        await self.store.open()

    async def asyncTearDown(self):
        await self.store.close()
        self.temp.cleanup()

    async def _save(self, update_id=10, text="Original answer"):
        self.assertTrue(await self.store.claim_inbound_update(update_id))
        self.assertTrue(await self.store.save_reply_to_outbox(update_id, 7, 77, text))
        cursor = await self.store.db.execute(
            "SELECT id,update_id,chat_id,text,status FROM reply_outbox WHERE update_id=?", (update_id,))
        return dict(await cursor.fetchone())

    async def _start_generation(self, update_id, *, user_id=7, chat_id=77, text="user turn"):
        self.assertTrue(await self.store.claim_inbound_update(
            update_id, user_id=user_id, chat_id=chat_id, message_text=text))
        self.assertEqual(await self.store.reserve_ai_request(
            user_id, per_user_limit=10, global_limit=100, min_interval_seconds=0,
            update_id=update_id), "ok")
        return await self.store.begin_inbound_generation(update_id)

    async def test_additive_migration_keeps_existing_conversation_data(self):
        legacy_path = Path(self.temp.name) / "legacy.db"
        connection = sqlite3.connect(legacy_path)
        connection.executescript("""
            CREATE TABLE conversations (
                user_id INTEGER NOT NULL, chat_id INTEGER NOT NULL, character_id TEXT NOT NULL,
                world_mode TEXT NOT NULL DEFAULT 'story_world', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, chat_id)
            );
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, chat_id INTEGER NOT NULL,
                role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE inbound_updates (
                update_id INTEGER PRIMARY KEY,
                status TEXT NOT NULL CHECK(status IN ('processing','completed')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            INSERT INTO conversations(user_id,chat_id,character_id) VALUES(9,99,'felix');
            INSERT INTO messages(user_id,chat_id,role,content) VALUES(9,99,'user','preserved');
            INSERT INTO inbound_updates(update_id,status) VALUES(55,'processing');
        """)
        connection.commit()
        connection.close()
        legacy = Store(legacy_path)
        await legacy.open()
        try:
            self.assertEqual(await legacy.get_history(9, 99), [{"role": "user", "content": "preserved"}])
            cursor = await legacy.db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('inbound_updates','reply_outbox')")
            self.assertEqual({row[0] for row in await cursor.fetchall()}, {"inbound_updates", "reply_outbox"})
            cursor = await legacy.db.execute(
                "SELECT generation_state,generation_attempts FROM inbound_updates WHERE update_id=55")
            self.assertEqual(tuple(await cursor.fetchone()), ("processing", 1))
            with self.assertRaises(RuntimeError):
                await legacy.recover_interrupted_generations(instance_lock_handle=None)
            recovered = await legacy.recover_interrupted_generations(instance_lock_handle=123)
            self.assertEqual(recovered["exhausted"][0]["reason"], "recovery metadata missing")
            self.assertEqual((await legacy.get_history(9, 99))[0]["content"], "preserved")
        finally:
            await legacy.close()

    async def _run_until(self, sender, condition):
        task = asyncio.create_task(sender.run())
        try:
            async def wait_until_condition():
                while not await condition():
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(wait_until_condition(), timeout=3)
        finally:
            sender.stop()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_same_text_with_different_update_ids_creates_two_replies(self):
        for update_id in (101, 102):
            self.assertTrue(await self.store.claim_inbound_update(update_id))
            self.assertTrue(await self.store.save_reply_to_outbox(update_id, 7, 77, "same text"))
        first = await self.store.claim_outbox_reply()
        second = await self.store.claim_outbox_reply()
        self.assertEqual({first["update_id"], second["update_id"]}, {101, 102})
        self.assertEqual(first["text"], second["text"])

    async def test_update_id_unique_constraint_allows_only_one_logical_reply(self):
        self.assertTrue(await self.store.claim_inbound_update(151))
        self.assertTrue(await self.store.save_reply_to_outbox(151, 7, 77, "first answer"))
        self.assertFalse(await self.store.save_reply_to_outbox(151, 7, 77, "second answer"))
        cursor = await self.store.db.execute("SELECT COUNT(*) FROM reply_outbox WHERE update_id=151")
        self.assertEqual((await cursor.fetchone())[0], 1)

    async def test_parallel_senders_cannot_claim_one_reply_twice(self):
        await self.store.claim_inbound_update(201)
        await self.store.save_reply_to_outbox(201, 7, 77, "one")
        other_store = Store(self.path)
        await other_store.open()
        try:
            results = await asyncio.gather(self.store.claim_outbox_reply(), other_store.claim_outbox_reply())
            self.assertEqual(sum(result is not None for result in results), 1)
        finally:
            await other_store.close()

    async def test_processing_recovery_requires_instance_lock_and_preserves_quotas(self):
        generation = await self._start_generation(211)
        self.assertEqual(generation["generation_attempts"], 1)
        row = await self._inbound(211)
        self.assertEqual(row["generation_state"], "processing")
        self.assertIsNotNone(row["processing_started_at"])
        before = await self._global_requests()
        with self.assertRaises(RuntimeError):
            await self.store.recover_interrupted_generations(instance_lock_handle=None)
        self.assertEqual((await self._inbound(211))["generation_state"], "processing")

        recovered = await self.store.recover_interrupted_generations(instance_lock_handle=123)
        self.assertEqual([item["update_id"] for item in recovered["recoverable"]], [211])
        retry = await self.store.begin_inbound_generation(211)
        self.assertEqual(retry["generation_attempts"], 2)
        self.assertEqual(await self._global_requests(), before)

    async def test_second_interruption_is_terminal_and_not_recovered_again(self):
        await self._start_generation(221)
        await self.store.recover_interrupted_generations(instance_lock_handle=123)
        retry = await self.store.begin_inbound_generation(221)
        self.assertEqual(retry["generation_attempts"], 2)
        recovered = await self.store.recover_interrupted_generations(instance_lock_handle=123)
        self.assertEqual(recovered["recoverable"], [])
        self.assertEqual(recovered["exhausted"][0]["reason"], "recovery attempt limit reached")
        self.assertEqual((await self._inbound(221))["generation_state"], "recovery_exhausted")
        again = await self.store.recover_interrupted_generations(instance_lock_handle=123)
        self.assertEqual(again["exhausted"], [])

    async def test_one_update_cannot_start_two_generations_in_parallel(self):
        await self.store.claim_inbound_update(231, user_id=7, chat_id=77, message_text="turn")
        await self.store.reserve_ai_request(7, per_user_limit=10, global_limit=100,
                                            min_interval_seconds=0, update_id=231)
        other_store = Store(self.path)
        await other_store.open()
        try:
            results = await asyncio.gather(
                self.store.begin_inbound_generation(231), other_store.begin_inbound_generation(231))
            self.assertEqual(sum(result is not None for result in results), 1)
            self.assertEqual((await self._inbound(231))["generation_attempts"], 1)
        finally:
            await other_store.close()

    async def test_saved_outbox_answer_prevents_generation_recovery(self):
        await self._start_generation(241)
        await self.store.save_reply_to_outbox(241, 7, 77, "already generated")
        await self.store.db.execute(
            "UPDATE inbound_updates SET generation_state='processing',status='processing' WHERE update_id=241")
        await self.store.db.commit()
        recovered = await self.store.recover_interrupted_generations(instance_lock_handle=123)
        self.assertEqual(recovered["recoverable"], [])
        self.assertEqual((await self._inbound(241))["generation_state"], "completed")
        self.assertIsNone(await self.store.begin_inbound_generation(241))
        cursor = await self.store.db.execute("SELECT text FROM reply_outbox WHERE update_id=241")
        self.assertEqual((await cursor.fetchone())[0], "already generated")

    async def test_outbox_and_assistant_history_insert_rollback_together(self):
        await self._start_generation(251)
        await self.store.db.execute("""
            CREATE TRIGGER reject_assistant BEFORE INSERT ON messages
            WHEN NEW.role='assistant' BEGIN SELECT RAISE(ABORT,'mock failure'); END
        """)
        await self.store.db.commit()
        with self.assertRaises(Exception):
            await self.store.save_reply_to_outbox(251, 7, 77, "atomic answer")
        cursor = await self.store.db.execute("SELECT COUNT(*) FROM reply_outbox WHERE update_id=251")
        self.assertEqual((await cursor.fetchone())[0], 0)
        self.assertEqual((await self.store.get_history(7, 77))[-1]["role"], "user")

    async def _inbound(self, update_id):
        cursor = await self.store.db.execute("SELECT * FROM inbound_updates WHERE update_id=?", (update_id,))
        return dict(await cursor.fetchone())

    async def _global_requests(self):
        cursor = await self.store.db.execute("SELECT COALESCE(SUM(requests),0) FROM daily_global_usage")
        return (await cursor.fetchone())[0]

    async def test_successful_delivery_persists_sent_and_telegram_message_id(self):
        record = await self._save(301, "persisted answer")
        bot = MockBot()
        sender = OutboxSender(self.store, bot, poll_seconds=0.01)
        await self._run_until(sender, bot.delivered.wait)
        saved = await self.store.get_outbox_reply(record["id"])
        self.assertEqual(saved["status"], "sent")
        self.assertEqual(saved["telegram_message_id"], 501)

    async def test_restart_delivers_pending_answer_without_qwen(self):
        record = await self._save(401, "stored with no generation on restart")
        await self.store.close()
        self.store = Store(self.path)
        await self.store.open()
        bot = MockBot()
        sender = OutboxSender(self.store, bot, poll_seconds=0.01)
        await self._run_until(sender, bot.delivered.wait)
        self.assertEqual(bot.sent, [(77, "stored with no generation on restart")])
        self.assertEqual((await self.store.get_outbox_reply(record["id"]))["status"], "sent")

    async def test_uncertain_send_after_restart_retries_original_text_at_least_once(self):
        record = await self._save(501, "unchanged original answer")
        record = await self.store.claim_outbox_reply()
        self.assertEqual(record["status"], "sending")
        # Simulate Telegram accepting the send before the process dies prior to SQLite acknowledgement.
        first_bot = MockBot()
        await first_bot.send_message(chat_id=record["chat_id"], text=record["text"])
        await self.store.close()
        self.store = Store(self.path)
        await self.store.open()
        self.assertEqual(await self.store.recover_outbox(), 1)
        second_bot = MockBot()
        sender = OutboxSender(self.store, second_bot, poll_seconds=0.01)
        await self._run_until(sender, second_bot.delivered.wait)
        self.assertEqual(second_bot.sent, [(77, "unchanged original answer")])
        saved = await self.store.get_outbox_reply(record["id"])
        self.assertEqual(saved["status"], "sent")

    async def test_temporary_and_permanent_telegram_failures_differ(self):
        record = await self._save(601, "retry this")
        temporary = TelegramNetworkError(
            method=SendMessage(chat_id=77, text="retry this"),
            message="offline",
        )
        sender = OutboxSender(
            self.store, MockBot(failure=temporary),
            max_attempts=3, poll_seconds=0.01
        )
        await self._run_until(
            sender,
            lambda: self._status_is(
                record["id"], "pending", min_attempts=1
            )
        )

        saved_temporary = await self.store.get_outbox_reply(record["id"])
        self.assertEqual(saved_temporary["last_error"], "TelegramNetworkError")

        # Изолируем следующий сценарий:
        # предыдущая запись уже проверена и не должна снова попадать отправителю.
        await self.store.retry_outbox_reply(
            record["id"],
            error="test_cleanup",
            delay=0,
            max_attempts=3,
            permanent=True,
        )

        permanent_record = await self._save(602, "permanent error")
        permanent = TelegramBadRequest(
            method=SendMessage(chat_id=77, text="permanent error"),
            message="bad request",
        )
        sender = OutboxSender(
            self.store, MockBot(failure=permanent),
            max_attempts=3, poll_seconds=0.01
        )
        await self._run_until(
            sender,
            lambda: self._status_is(permanent_record["id"], "failed")
        )

        permanent_saved = await self.store.get_outbox_reply(
            permanent_record["id"]
        )
        self.assertEqual(permanent_saved["status"], "failed")
        self.assertEqual(permanent_saved["last_error"], "TelegramBadRequest")

        uncertain_record = await self._save(603, "uncertain delivery")
        uncertain = TelegramNetworkError(
            method=SendMessage(chat_id=77, text="uncertain delivery"),
            message="offline",
        )
        sender = OutboxSender(
            self.store, MockBot(failure=uncertain),
            max_attempts=1, poll_seconds=0.01
        )
        await self._run_until(
            sender,
            lambda: self._status_is(
                uncertain_record["id"], "unknown", min_attempts=1
            )
        )

        uncertain_saved = await self.store.get_outbox_reply(
            uncertain_record["id"]
        )
        self.assertEqual(uncertain_saved["status"], "unknown")
        self.assertEqual(uncertain_saved["last_error"], "TelegramNetworkError")

    async def _status_is(self, outbox_id, status, min_attempts=0):
        record = await self.store.get_outbox_reply(outbox_id)
        return record is not None and record["status"] == status and record["attempts"] >= min_attempts


if __name__ == "__main__":
    unittest.main()
