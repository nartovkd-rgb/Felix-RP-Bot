from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher

from bot.ai_client import AIClient, AIUnavailableError, AITimeouts
from bot.context_builder import ContextBuilder
from bot.instance_lock import acquire_instance_mutex, release_instance_mutex
from bot.memory import Memory
from bot.outbox_sender import OutboxSender
from bot.telegram_handler import create_router, register_telegram_commands
from config import Settings
from database.store import Store


RECOVERY_ERROR_MESSAGE = "\u0421\u0435\u0439\u0447\u0430\u0441 \u044f \u043d\u0435 \u043c\u043e\u0433\u0443 \u043e\u0442\u0432\u0435\u0442\u0438\u0442\u044c \u0438\u0437-\u0437\u0430 \u0442\u0435\u0445\u043d\u0438\u0447\u0435\u0441\u043a\u043e\u0439 \u043d\u0435\u043f\u043e\u043b\u0430\u0434\u043a\u0438. \u041f\u043e\u043f\u0440\u043e\u0431\u0443\u0439 \u043f\u043e\u0437\u0436\u0435."


async def _recover_generations(store: Store, ai: AIClient, bot: Bot,
                               context: ContextBuilder, recovery: dict[str, list[dict]],
                               max_tokens: int) -> None:
    log = logging.getLogger(__name__)
    for record in recovery["exhausted"]:
        log.error("Qwen recovery exhausted update_id=%s reason=%s",
                  record["update_id"], record["reason"])
        if record["chat_id"] is not None:
            try:
                await bot.send_message(chat_id=record["chat_id"], text=RECOVERY_ERROR_MESSAGE)
            except Exception as exc:
                log.error("Could not send recovery failure notice update_id=%s category=%s",
                          record["update_id"], type(exc).__name__)

    for record in recovery["recoverable"]:
        update_id = record["update_id"]
        generation = await store.begin_inbound_generation(update_id)
        if generation is None:
            log.error("Could not claim recovered generation update_id=%s", update_id)
            continue
        log.warning("Resuming interrupted Qwen generation update_id=%s attempt=%s",
                    update_id, generation["generation_attempts"])
        try:
            prompt = await context.build(record["user_id"], record["chat_id"])
            result = await ai.stream_complete(prompt, max_tokens=max_tokens)
            await store.save_reply_to_outbox(update_id, record["user_id"], record["chat_id"], result.text)
            log.info("Recovered Qwen answer persisted update_id=%s", update_id)
        except Exception as exc:
            await store.finish_inbound_update(update_id)
            category = exc.category if isinstance(exc, AIUnavailableError) else type(exc).__name__
            log.error("Recovered Qwen generation failed update_id=%s category=%s", update_id, category)
            try:
                await bot.send_message(chat_id=record["chat_id"], text=RECOVERY_ERROR_MESSAGE)
            except Exception as send_exc:
                log.error("Could not send recovery failure notice update_id=%s category=%s",
                          update_id, type(send_exc).__name__)


async def run(*, instance_lock_handle: int | None = None) -> None:
    if instance_lock_handle is None:
        raise RuntimeError("Felix RP Bot startup requires its exclusive instance lock")
    settings = Settings.from_env()
    settings.validate_for_bot()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # The OpenAI SDK logs HTTP retry attempts and retryable status codes at DEBUG.
    # Its request diagnostics include metadata only, never prompts or API keys.
    logging.getLogger("openai._base_client").setLevel(logging.WARNING)
    store = Store(settings.database_path)
    await store.open()
    ai = AIClient(test_mode=settings.test_mode, api_key=settings.ai_api_key,
                  base_url=settings.ai_api_base_url, model=settings.ai_model,
                  timeouts=AITimeouts(
                      connect=settings.ai_connect_timeout,
                      read=settings.ai_read_timeout,
                      write=settings.ai_write_timeout,
                      pool=settings.ai_pool_timeout,
                  ))
    bot = Bot(settings.telegram_bot_token)
    try:
        generation_recovery = await store.recover_interrupted_generations(
            instance_lock_handle=instance_lock_handle)
        recovered_outbox = await store.recover_outbox()
        if recovered_outbox:
            logging.getLogger(__name__).warning(
                "Recovered %s uncertain outbox deliveries for at-least-once retry", recovered_outbox)
        context_builder = ContextBuilder(settings.character_dir, store, settings.history_limit)
        await _recover_generations(store, ai, bot, context_builder, generation_recovery,
                                   settings.ai_max_output_tokens)
    except Exception:
        await bot.session.close()
        await ai.close()
        await store.close()
        raise
    outbox_sender = OutboxSender(store, bot)
    outbox_task = asyncio.create_task(outbox_sender.run(), name="telegram-outbox-sender")
    dispatcher = Dispatcher()
    dispatcher.include_router(create_router(ai, context_builder,
                                             Memory(store),
                                             bot_public=settings.bot_public,
                                             allowed_user_ids=settings.bot_allowed_user_ids,
                                             max_requests_per_user_per_day=settings.bot_max_requests_per_user_per_day,
                                             max_requests_global_per_day=settings.bot_max_requests_global_per_day,
                                             min_seconds_between_messages=settings.bot_min_seconds_between_messages,
                                             max_concurrent_ai_requests=settings.bot_max_concurrent_ai_requests,
                                             max_reply_tokens=settings.ai_max_output_tokens))
    try:
        await register_telegram_commands(bot)
        await dispatcher.start_polling(bot)
    finally:
        outbox_sender.stop()
        outbox_task.cancel()
        await asyncio.gather(outbox_task, return_exceptions=True)
        await bot.session.close()
        await ai.close()
        await store.close()


if __name__ == "__main__":
    mutex_handle = acquire_instance_mutex()
    if mutex_handle is None:
        print("Felix RP Bot is already running; this instance will exit without polling.")
        raise SystemExit(0)
    try:
        asyncio.run(run(instance_lock_handle=mutex_handle))
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        release_instance_mutex(mutex_handle)
