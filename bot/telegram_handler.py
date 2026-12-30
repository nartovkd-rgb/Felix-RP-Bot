from __future__ import annotations

import asyncio
import logging
from collections.abc import Set
from weakref import WeakValueDictionary

from aiogram import Router
from aiogram.filters import Command
from aiogram.types import BotCommand, Message

from bot.ai_client import AIClient, AIUnavailableError
from bot.context_builder import ContextBuilder
from bot.memory import Memory
from database.store import Store

log = logging.getLogger(__name__)
TELEGRAM_LIMIT = 4000
DAILY_USER_LIMIT_EXEMPT_IDS = frozenset({2007712632})


def telegram_commands() -> list[BotCommand]:
    return [
        BotCommand(command="start", description="да начнем же шоу!"),
        BotCommand(command="reset", description="забыть наш диалог навсегда.."),
        BotCommand(command="about", description="ах! я ждал пока ты спросишь!~"),
    ]


async def register_telegram_commands(bot) -> None:
    await bot.set_my_commands(telegram_commands())


class RequestReservation:
    def __init__(self, store: Store, *, per_user_limit: int, global_limit: int,
                 min_interval_seconds: float):
        self.store = store
        self.per_user_limit = per_user_limit
        self.global_limit = global_limit
        self.min_interval_seconds = min_interval_seconds

    async def reserve(self, user_id: int, *, update_id: int | None = None) -> str:
        return await self.store.reserve_ai_request(
            user_id,
            per_user_limit=(None if user_id in DAILY_USER_LIMIT_EXEMPT_IDS
                            else self.per_user_limit),
            global_limit=self.global_limit,
            min_interval_seconds=self.min_interval_seconds,
            update_id=update_id,
        )


def split_message(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    def units(value: str) -> int:
        return len(value.encode("utf-16-le")) // 2

    parts = []
    while units(text) > limit:
        split_at = min(len(text), limit)
        while split_at > 0 and units(text[:split_at]) > limit:
            split_at -= 1
        newline = text.rfind("\n", 0, split_at + 1)
        space = text.rfind(" ", 0, split_at + 1)
        boundary = newline if newline >= split_at // 2 else space
        if boundary >= split_at // 2:
            split_at = boundary
        parts.append(text[:split_at].strip())
        text = text[split_at:].lstrip()
    if text:
        parts.append(text)
    return parts or [""]


def create_router(ai: AIClient, context: ContextBuilder, memory: Memory, *,
                  bot_public: bool = False, allowed_user_ids: Set[int] = frozenset(),
                  max_requests_per_user_per_day: int = 5,
                  max_requests_global_per_day: int = 30,
                  min_seconds_between_messages: float = 8.0,
                  max_concurrent_ai_requests: int = 2,
                  max_reply_tokens: int = 600) -> Router:
    router = Router()
    allowed = frozenset(allowed_user_ids)
    ai_semaphore = asyncio.Semaphore(max_concurrent_ai_requests)
    user_locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()

    def lock_for(user_id: int) -> asyncio.Lock:
        lock = user_locks.get(user_id)
        if lock is None:
            lock = asyncio.Lock()
            user_locks[user_id] = lock
        return lock
    reservation = RequestReservation(
        context.store,
        per_user_limit=max_requests_per_user_per_day,
        global_limit=max_requests_global_per_day,
        min_interval_seconds=min_seconds_between_messages,
    )

    @router.message(Command("start"))
    async def start(message: Message) -> None:
        await message.answer("ОХ дорогуша, ты уже тут?\n\n/reset - забыть наш диалог навсегда..\n/start - да начнем же шоу!\n/about - ах! я ждал пока ты спросишь!~")

    @router.message(Command("about"))
    async def about(message: Message) -> None:
        await message.answer("Я - Феликс (не настоящий к сожалению человек, разве что в наших мечтах..), самый прекрасный, умный и богатый мужчина, как минимум когда стою возле Пича, пхаха! Спроси у меня все что пожелает твое сердечко")

    @router.message(Command("myid"))
    async def myid(message: Message) -> None:
        if message.from_user is None:
            await message.answer("Не удалось определить Telegram user ID для этого сообщения.")
            return
        await message.answer(f"Твой Telegram user ID: {message.from_user.id}")

    @router.message(Command("reset"))
    async def reset(message: Message) -> None:
        if message.from_user is None:
            await message.answer("Не удалось определить пользователя этого сообщения.")
            return
        async with lock_for(message.from_user.id):
            await memory.clear_user(message.from_user.id)
        await message.answer("Всё, дорогуша, прошлое забыто. Начнём с чистого листа.")

    async def keep_typing(message: Message) -> None:
        while True:
            try:
                await message.bot.send_chat_action(chat_id=message.chat.id, action="typing")
            except Exception:
                return
            await asyncio.sleep(4)

    async def process_message(message: Message, user_id: int, chat_id: int, update_id: int) -> None:
        if not message.text:
            await message.answer("Пока я могу отвечать только на текстовые сообщения.")
            return

        try:
            if not await context.store.claim_inbound_update(
                update_id, user_id=user_id, chat_id=chat_id, message_text=message.text):
                log.info("Duplicate Telegram update ignored update_id=%s", update_id)
                return
        except Exception:
            log.exception("Could not claim Telegram update update_id=%s", update_id)
            await message.answer("Сейчас я не могу принять сообщение из-за технической неполадки. Попробуй позже.")
            return

        try:
            reservation_status = await reservation.reserve(user_id, update_id=update_id)
        except Exception:
            log.error("Could not reserve AI request budget for user_id=%s", user_id)
            await context.store.finish_inbound_update(update_id)
            await message.answer("Сейчас я не могу принять сообщение из-за технической неполадки. Попробуй позже.")
            return
        if reservation_status == "rate_limited":
            await context.store.finish_inbound_update(update_id)
            await message.answer("Ох, дорогуша, не торопи меня — дай ответу остыть хотя бы пару секунд.")
            return
        if reservation_status == "user_daily_limit":
            await context.store.finish_inbound_update(update_id)
            await message.answer("На сегодня нашего общения достаточно, дорогуша. Загляни завтра.")
            return
        if reservation_status == "global_daily_limit":
            await context.store.finish_inbound_update(update_id)
            await message.answer("На сегодня шоу уже переполнено, дорогуша. Попробуй завтра.")
            return

        generation = await context.store.begin_inbound_generation(update_id)
        if generation is None:
            await context.store.finish_inbound_update(update_id)
            await message.answer("Сейчас я не могу ответить из-за технической неполадки. Попробуй позже.")
            return
        typing_task = None
        try:
            prompt = await context.build(user_id, chat_id)
            typing_task = asyncio.create_task(keep_typing(message))
            async with ai_semaphore:
                result = await ai.stream_complete(prompt, max_tokens=max_reply_tokens)
        except AIUnavailableError as exc:
            log.error("AI response failed category=%s user_id=%s", exc.category, user_id)
            await context.store.finish_inbound_update(update_id)
            await message.answer("Сейчас я не могу ответить из-за технической неполадки. Попробуй позже.")
            return
        except Exception as exc:
            log.error("AI generation failed category=%s user_id=%s", type(exc).__name__, user_id)
            await context.store.finish_inbound_update(update_id)
            await message.answer("Сейчас я не могу ответить из-за технической неполадки. Попробуй позже.")
            return
        finally:
            if typing_task is not None:
                typing_task.cancel()
                await asyncio.gather(typing_task, return_exceptions=True)

        await context.store.save_reply_to_outbox(update_id, user_id, chat_id, result.text)
        log.info("AI usage model=%s user_id=%s prompt_tokens=%s completion_tokens=%s total_tokens=%s",
                 ai.model or "test-mode", user_id, result.prompt_tokens,
                 result.completion_tokens, result.total_tokens)

    @router.message()
    async def incoming(message: Message, event_update=None) -> None:
        if message.from_user is None:
            return
        user_id, chat_id = message.from_user.id, message.chat.id
        if not bot_public and user_id not in allowed:
            await message.answer("Бот сейчас доступен только пользователям из списка закрытого тестирования.")
            return
        # Serialize turns and /reset for one sender, while different users may still
        # use the configured global concurrency slots in parallel.
        update_id = getattr(event_update, "update_id", None)
        if update_id is None:
            log.error("Telegram update id missing; refusing AI generation")
            await message.answer("Сейчас я не могу принять сообщение из-за технической неполадки. Попробуй позже.")
            return
        async with lock_for(user_id):
            await process_message(message, user_id, chat_id, update_id)

    return router
