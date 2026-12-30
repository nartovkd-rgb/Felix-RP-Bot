"""Application configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str | None
    ai_api_key: str | None
    ai_api_base_url: str | None
    ai_model: str | None
    test_mode: bool
    database_path: Path
    character_dir: Path
    rate_limit_seconds: float = 2.0
    history_limit: int = 20
    ai_connect_timeout: float = 20.0
    ai_read_timeout: float = 180.0
    ai_write_timeout: float = 30.0
    ai_pool_timeout: float = 20.0
    bot_allowed_user_ids: frozenset[int] = frozenset()
    bot_public: bool = False
    bot_max_requests_per_user_per_day: int = 5
    bot_max_requests_global_per_day: int = 30
    bot_min_seconds_between_messages: float = 8.0
    bot_max_concurrent_ai_requests: int = 2
    ai_max_output_tokens: int = 600

    @classmethod
    def from_env(cls, *, env_file: str | Path | None = None) -> "Settings":
        if env_file is not None:
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)
        mode = os.getenv("TEST_MODE", "false").strip().lower() in {"1", "true", "yes", "on"}
        return cls(
            telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN") or None,
            ai_api_key=os.getenv("AI_API_KEY") or None,
            ai_api_base_url=os.getenv("AI_API_BASE_URL") or None,
            ai_model=os.getenv("AI_MODEL") or None,
            test_mode=mode,
            database_path=Path(os.getenv("DATABASE_PATH", "data/felix.db")),
            character_dir=Path(os.getenv("CHARACTER_DIR", "character")),
            ai_connect_timeout=float(os.getenv("AI_CONNECT_TIMEOUT", "20")),
            ai_read_timeout=float(os.getenv("AI_READ_TIMEOUT", "180")),
            ai_write_timeout=float(os.getenv("AI_WRITE_TIMEOUT", "30")),
            ai_pool_timeout=float(os.getenv("AI_POOL_TIMEOUT", "20")),
            bot_allowed_user_ids=_parse_user_ids(os.getenv("BOT_ALLOWED_USER_IDS", "")),
            bot_public=os.getenv("BOT_PUBLIC", "false").strip().lower() in {"1", "true", "yes", "on"},
            bot_max_requests_per_user_per_day=int(os.getenv("BOT_MAX_REQUESTS_PER_USER_PER_DAY", "5")),
            bot_max_requests_global_per_day=int(os.getenv("BOT_MAX_REQUESTS_GLOBAL_PER_DAY", "30")),
            bot_min_seconds_between_messages=float(os.getenv("BOT_MIN_SECONDS_BETWEEN_MESSAGES", "8")),
            bot_max_concurrent_ai_requests=int(os.getenv("BOT_MAX_CONCURRENT_AI_REQUESTS", "2")),
            ai_max_output_tokens=int(os.getenv("AI_MAX_OUTPUT_TOKENS", "600")),
        )

    def validate_for_bot(self) -> None:
        if not self.telegram_bot_token:
            raise ValueError("TELEGRAM_BOT_TOKEN не задан в .env")
        if not self.test_mode and not all((self.ai_api_key, self.ai_api_base_url, self.ai_model)):
            raise ValueError("Для AI-режима задайте AI_API_KEY, AI_API_BASE_URL и AI_MODEL")
        if self.bot_max_requests_per_user_per_day < 1 or self.bot_max_requests_global_per_day < 1:
            raise ValueError("Дневные лимиты запросов должны быть положительными")
        if self.bot_min_seconds_between_messages < 0:
            raise ValueError("BOT_MIN_SECONDS_BETWEEN_MESSAGES не может быть отрицательным")
        if self.bot_max_concurrent_ai_requests < 1 or self.ai_max_output_tokens < 1:
            raise ValueError("Лимит параллельных запросов и токенов должен быть положительным")


def _parse_user_ids(value: str) -> frozenset[int]:
    ids: set[int] = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            user_id = int(item)
        except ValueError as exc:
            raise ValueError("BOT_ALLOWED_USER_IDS должен содержать числовые ID через запятую") from exc
        if user_id <= 0:
            raise ValueError("Telegram user ID должен быть положительным числом")
        ids.add(user_id)
    return frozenset(ids)
