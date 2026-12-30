from __future__ import annotations

import asyncio
import logging

from aiogram.exceptions import (
    TelegramAPIError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)

from bot.telegram_handler import split_message
from database.store import Store

log = logging.getLogger(__name__)


class OutboxSender:
    """One bounded, sequential sender for persisted Telegram replies."""

    def __init__(self, store: Store, bot, *, max_attempts: int = 5, poll_seconds: float = 1.0):
        self.store = store
        self.bot = bot
        self.max_attempts = max_attempts
        self.poll_seconds = poll_seconds
        self._stop = asyncio.Event()

    async def run(self) -> None:
        while not self._stop.is_set():
            try:
                record = await self.store.claim_outbox_reply()
            except Exception:
                log.exception("Could not claim Telegram outbox reply")
                await self._wait()
                continue
            if record is None:
                await self._wait()
                continue

            log.info("Outbox delivery attempt update_id=%s attempt=%s", record["update_id"], record["attempts"])
            try:
                message_id = None
                for part in split_message(record["text"]):
                    message = await self.bot.send_message(chat_id=record["chat_id"], text=part)
                    message_id = message.message_id
                await self.store.mark_outbox_sent(record["id"], message_id)
                log.info("Outbox delivery confirmed update_id=%s telegram_message_id=%s",
                         record["update_id"], message_id)
            except TelegramRetryAfter as exc:
                delay = max(float(exc.retry_after), 1.0)
                final_attempt = record["attempts"] >= self.max_attempts
                await self._record_failure(
                    record, "rate_limited", delay, permanent=final_attempt
                )
            except (TelegramNetworkError, TelegramServerError) as exc:
                delay = min(2 ** max(0, record["attempts"] - 1), 30)
                await self._record_failure(record, type(exc).__name__, delay)
            except TelegramAPIError as exc:
                await self._record_failure(record, type(exc).__name__, 0, permanent=True)
            except Exception as exc:
                # Unknown send failures may have reached Telegram; bounded retries use at-least-once delivery.
                delay = min(2 ** max(0, record["attempts"] - 1), 30)
                await self._record_failure(record, type(exc).__name__, delay)

    async def _record_failure(self, record: dict, category: str, delay: float, *, permanent: bool = False) -> None:
        try:
            status = await self.store.retry_outbox_reply(
                record["id"], error=category, delay=delay,
                max_attempts=self.max_attempts, permanent=permanent,
            )
        except Exception:
            log.exception("Could not update Telegram outbox failure update_id=%s", record["update_id"])
            return
        log.error("Outbox delivery failed update_id=%s category=%s status=%s retry_delay=%s",
                  record["update_id"], category, status, delay if status == "pending" else None)

    async def _wait(self) -> None:
        try:
            await asyncio.wait_for(self._stop.wait(), timeout=self.poll_seconds)
        except asyncio.TimeoutError:
            pass

    def stop(self) -> None:
        self._stop.set()
