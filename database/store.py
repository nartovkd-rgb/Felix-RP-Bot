from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from pathlib import Path

import aiosqlite


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.db: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = await aiosqlite.connect(self.path)
        self.db.row_factory = aiosqlite.Row
        await self.db.execute("PRAGMA foreign_keys = ON")
        await self.db.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (
            user_id INTEGER NOT NULL, chat_id INTEGER NOT NULL, character_id TEXT NOT NULL,
            world_mode TEXT NOT NULL DEFAULT 'story_world', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (user_id, chat_id)
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, chat_id INTEGER NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id, chat_id) REFERENCES conversations(user_id, chat_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_messages_owner ON messages(user_id, chat_id, id);
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, chat_id INTEGER NOT NULL,
            content TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id, chat_id) REFERENCES conversations(user_id, chat_id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS daily_user_usage (
            user_id INTEGER NOT NULL, day TEXT NOT NULL, requests INTEGER NOT NULL,
            PRIMARY KEY (user_id, day)
        );
        CREATE TABLE IF NOT EXISTS daily_global_usage (
            day TEXT PRIMARY KEY, requests INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS user_request_clock (
            user_id INTEGER PRIMARY KEY, last_requested_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS inbound_updates (
            update_id INTEGER PRIMARY KEY,
            status TEXT NOT NULL CHECK(status IN ('processing','completed')),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            generation_attempts INTEGER NOT NULL DEFAULT 0,
            processing_started_at REAL,
            generation_state TEXT NOT NULL DEFAULT 'completed'
                CHECK(generation_state IN ('pending','queued','processing','completed','recovery_exhausted')),
            user_id INTEGER,
            chat_id INTEGER,
            message_text TEXT,
            user_message_saved INTEGER NOT NULL DEFAULT 0,
            generation_error TEXT
        );
        CREATE TABLE IF NOT EXISTS reply_outbox (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            update_id INTEGER NOT NULL UNIQUE REFERENCES inbound_updates(update_id),
            chat_id INTEGER NOT NULL,
            text TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('pending','sending','sent','failed','unknown')),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            attempts INTEGER NOT NULL DEFAULT 0,
            next_attempt_at REAL NOT NULL DEFAULT 0,
            telegram_message_id INTEGER,
            last_error TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_reply_outbox_delivery
            ON reply_outbox(status, next_attempt_at, id);
        """)
        await self._migrate_inbound_updates()
        await self._migrate_reply_outbox_status()
        await self.db.commit()

    async def _migrate_inbound_updates(self) -> None:
        """Add generation recovery fields without rebuilding or deleting old rows."""
        db = self._conn()
        cursor = await db.execute("PRAGMA table_info(inbound_updates)")
        columns = {row[1] for row in await cursor.fetchall()}
        additions = {
            "generation_attempts": "INTEGER NOT NULL DEFAULT 0",
            "processing_started_at": "REAL",
            "generation_state": "TEXT NOT NULL DEFAULT 'completed'",
            "user_id": "INTEGER",
            "chat_id": "INTEGER",
            "message_text": "TEXT",
            "user_message_saved": "INTEGER NOT NULL DEFAULT 0",
            "generation_error": "TEXT",
        }
        for name, definition in additions.items():
            if name not in columns:
                await db.execute(f"ALTER TABLE inbound_updates ADD COLUMN {name} {definition}")
        # Older versions recorded only that an Update was claimed. Mark it as an
        # interrupted generation; recovery will safely terminalize it if metadata is absent.
        await db.execute(
            "UPDATE inbound_updates SET generation_state='processing',generation_attempts=1, "
            "processing_started_at=COALESCE(processing_started_at, CAST(strftime('%s','now') AS REAL)) "
            "WHERE status='processing' AND generation_state='completed'"
        )

    async def close(self) -> None:
        async with self._lock:
            if self.db is not None:
                await self.db.close()
                self.db = None

    def _conn(self) -> aiosqlite.Connection:
        if self.db is None:
            raise RuntimeError("Store is not open")
        return self.db

    async def _ensure_conversation(self, user_id: int, chat_id: int, character_id: str = "felix") -> None:
        await self._conn().execute(
            "INSERT OR IGNORE INTO conversations(user_id,chat_id,character_id) VALUES(?,?,?)",
            (user_id, chat_id, character_id),
        )

    async def ensure_conversation(self, user_id: int, chat_id: int, character_id: str = "felix") -> None:
        async with self._lock:
            db = self._conn()
            await self._ensure_conversation(user_id, chat_id, character_id)
            await db.commit()

    async def add_message(self, user_id: int, chat_id: int, role: str, content: str) -> None:
        async with self._lock:
            db = self._conn()
            await self._ensure_conversation(user_id, chat_id)
            await db.execute("INSERT INTO messages(user_id,chat_id,role,content) VALUES(?,?,?,?)",
                             (user_id, chat_id, role, content))
            await db.commit()

    async def claim_inbound_update(self, update_id: int, *, user_id: int | None = None,
                                   chat_id: int | None = None, message_text: str | None = None) -> bool:
        """Claim a Telegram update once and retain the minimum data needed for recovery."""
        async with self._lock:
            db = self._conn()
            cursor = await db.execute(
                "INSERT OR IGNORE INTO inbound_updates"
                "(update_id,status,generation_state,user_id,chat_id,message_text) "
                "VALUES(?,'processing','pending',?,?,?)",
                (update_id, user_id, chat_id, message_text),
            )
            await db.commit()
            return cursor.rowcount == 1

    async def finish_inbound_update(self, update_id: int) -> None:
        async with self._lock:
            db = self._conn()
            await db.execute(
                "UPDATE inbound_updates SET status='completed',generation_state='completed' WHERE update_id=?",
                (update_id,),
            )
            await db.commit()

    async def begin_inbound_generation(self, update_id: int, *, max_attempts: int = 2) -> dict | None:
        """Atomically start one queued generation, count it, and save its user turn once."""
        async with self._lock:
            db = self._conn()
            await db.execute("BEGIN IMMEDIATE")
            try:
                cursor = await db.execute(
                    "SELECT * FROM inbound_updates WHERE update_id=? AND generation_state='queued'",
                    (update_id,),
                )
                row = await cursor.fetchone()
                if row is None or row['generation_attempts'] >= max_attempts:
                    await db.rollback()
                    return None
                now = time.time()
                cursor = await db.execute(
                    "UPDATE inbound_updates SET generation_state='processing', "
                    "generation_attempts=generation_attempts+1,processing_started_at=?,generation_error=NULL "
                    "WHERE update_id=? AND generation_state='queued' AND generation_attempts<?",
                    (now, update_id, max_attempts),
                )
                if cursor.rowcount != 1:
                    await db.rollback()
                    return None
                if not row['user_message_saved'] and row['user_id'] is not None and row['chat_id'] is not None:
                    await self._ensure_conversation(row['user_id'], row['chat_id'])
                    await db.execute(
                        "INSERT INTO messages(user_id,chat_id,role,content) VALUES(?,?,'user',?)",
                        (row['user_id'], row['chat_id'], row['message_text'] or ""),
                    )
                    await db.execute("UPDATE inbound_updates SET user_message_saved=1 WHERE update_id=?", (update_id,))
                await db.commit()
                return {
                    "update_id": update_id,
                    "user_id": row['user_id'],
                    "chat_id": row['chat_id'],
                    "message_text": row['message_text'],
                    "generation_attempts": row['generation_attempts'] + 1,
                }
            except Exception:
                await db.rollback()
                raise

    async def recover_interrupted_generations(self, *, instance_lock_handle: int | None,
                                              max_attempts: int = 2) -> dict[str, list[dict]]:
        """Requeue interrupted work only while the caller holds the exclusive instance mutex."""
        if instance_lock_handle is None:
            raise RuntimeError("Generation recovery requires the Felix instance lock")
        async with self._lock:
            db = self._conn()
            await db.execute("BEGIN IMMEDIATE")
            try:
                exhausted_cursor = await db.execute(
                    "SELECT update_id,user_id,chat_id,generation_attempts,user_id IS NULL OR chat_id IS NULL "
                    "OR message_text IS NULL AS metadata_missing FROM inbound_updates "
                    "WHERE NOT EXISTS(SELECT 1 FROM reply_outbox o WHERE o.update_id=inbound_updates.update_id) "
                    "AND ((generation_state='pending' AND generation_attempts=0) OR "
                    "(generation_state='processing' AND (generation_attempts>=? OR user_id IS NULL "
                    "OR chat_id IS NULL OR message_text IS NULL)) OR "
                    "(generation_state='queued' AND generation_attempts>=?))",
                    (max_attempts, max_attempts),
                )
                exhausted_rows = [dict(row) for row in await exhausted_cursor.fetchall()]
                await db.execute(
                    "UPDATE inbound_updates SET status='completed',generation_state='completed', "
                    "generation_error=NULL WHERE generation_state IN ('processing','queued') "
                    "AND EXISTS(SELECT 1 FROM reply_outbox o WHERE o.update_id=inbound_updates.update_id)"
                )
                await db.execute(
                    "UPDATE inbound_updates SET generation_state='recovery_exhausted',status='completed', "
                    "generation_error='generation never started before shutdown' "
                    "WHERE generation_state='pending' AND generation_attempts=0"
                )
                await db.execute(
                    "UPDATE inbound_updates SET generation_state='recovery_exhausted',status='completed', "
                    "generation_error='recovery attempt limit reached' WHERE generation_state='processing' "
                    "AND generation_attempts>=?",
                    (max_attempts,),
                )
                await db.execute(
                    "UPDATE inbound_updates SET generation_state='recovery_exhausted',status='completed', "
                    "generation_error='recovery metadata missing' WHERE generation_state='processing' "
                    "AND generation_attempts<? AND (user_id IS NULL OR chat_id IS NULL OR message_text IS NULL)",
                    (max_attempts,),
                )
                await db.execute(
                    "UPDATE inbound_updates SET generation_state='queued',generation_error=NULL "
                    "WHERE generation_state='processing' AND generation_attempts<? "
                    "AND user_id IS NOT NULL AND chat_id IS NOT NULL AND message_text IS NOT NULL",
                    (max_attempts,),
                )
                await db.execute(
                    "UPDATE inbound_updates SET generation_state='recovery_exhausted',status='completed', "
                    "generation_error='recovery attempt limit reached' WHERE generation_state='queued' "
                    "AND generation_attempts>=?",
                    (max_attempts,),
                )
                recoverable_cursor = await db.execute(
                    "SELECT update_id,user_id,chat_id,message_text,generation_attempts "
                    "FROM inbound_updates WHERE generation_state='queued' AND generation_attempts<? "
                    "AND user_id IS NOT NULL AND chat_id IS NOT NULL AND message_text IS NOT NULL "
                    "ORDER BY update_id",
                    (max_attempts,),
                )
                result = {
                    "recoverable": [dict(row) for row in await recoverable_cursor.fetchall()],
                    "exhausted": [
                        {**row, "reason": (
                            "generation never started before shutdown" if row["generation_attempts"] == 0 else
                            "recovery metadata missing" if row["metadata_missing"] else
                            "recovery attempt limit reached")}
                        for row in exhausted_rows
                    ],
                }
                await db.commit()
                return result
            except Exception:
                await db.rollback()
                raise

    async def save_reply_to_outbox(self, update_id: int, user_id: int, chat_id: int, text: str) -> bool:
        """Persist the complete answer and assistant history before any Telegram send."""
        async with self._lock:
            db = self._conn()
            await db.execute("BEGIN IMMEDIATE")
            try:
                cursor = await db.execute(
                    "INSERT OR IGNORE INTO reply_outbox(update_id,chat_id,text,status) "
                    "VALUES(?,?,?,'pending')", (update_id, chat_id, text))
                if cursor.rowcount == 1:
                    await self._ensure_conversation(user_id, chat_id)
                    await db.execute(
                        "INSERT INTO messages(user_id,chat_id,role,content) VALUES(?,?,'assistant',?)",
                        (user_id, chat_id, text),
                    )
                await db.execute(
                    "UPDATE inbound_updates SET status='completed',generation_state='completed', "
                    "generation_error=NULL WHERE update_id=?", (update_id,))
                await db.commit()
                return cursor.rowcount == 1
            except Exception:
                await db.rollback()
                raise

    async def recover_outbox(self) -> int:
        """Apply at-least-once recovery to rows left in sending by a previous process."""
        async with self._lock:
            db = self._conn()
            await db.execute("BEGIN IMMEDIATE")
            try:
                cursor = await db.execute(
                    "UPDATE reply_outbox SET status='pending', next_attempt_at=0, "
                    "last_error='delivery outcome unknown after restart' WHERE status='sending'"
                )
                await db.commit()
                return cursor.rowcount
            except Exception:
                await db.rollback()
                raise

    async def _migrate_reply_outbox_status(self) -> None:
        db = self._conn()

        cursor = await db.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type='table' AND name='reply_outbox'"
        )
        row = await cursor.fetchone()

        if row is None:
            return

        schema = row[0] or ""
        if "'failed'" in schema:
            return

        cursor = await db.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name='reply_outbox_new'"
        )
        if await cursor.fetchone() is not None:
            raise RuntimeError(
                "Unexpected reply_outbox_new table; refusing automatic migration"
            )

        # Finish the previous schema migration transaction before rebuilding the outbox table.
        await db.commit()
        await db.execute("BEGIN IMMEDIATE")
        try:
            await db.execute("""
                CREATE TABLE reply_outbox_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    update_id INTEGER NOT NULL UNIQUE
                        REFERENCES inbound_updates(update_id),
                    chat_id INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK(status IN (
                            'pending','sending','sent','failed','unknown'
                        )),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    next_attempt_at REAL NOT NULL DEFAULT 0,
                    telegram_message_id INTEGER,
                    last_error TEXT
                )
            """)

            await db.execute("""
                INSERT INTO reply_outbox_new (
                    id, update_id, chat_id, text, status,
                    created_at, attempts, next_attempt_at,
                    telegram_message_id, last_error
                )
                SELECT
                    id, update_id, chat_id, text, status,
                    created_at, attempts, next_attempt_at,
                    telegram_message_id, last_error
                FROM reply_outbox
            """)

            await db.execute("DROP TABLE reply_outbox")
            await db.execute(
                "ALTER TABLE reply_outbox_new RENAME TO reply_outbox"
            )

            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_reply_outbox_delivery
                ON reply_outbox(status, next_attempt_at, id)
            """)

            await db.commit()
        except Exception:
            await db.rollback()
            raise
    async def claim_outbox_reply(self, now: float | None = None) -> dict | None:
        timestamp = time.time() if now is None else now
        async with self._lock:
            db = self._conn()
            await db.execute("BEGIN IMMEDIATE")
            try:
                cursor = await db.execute(
                    "SELECT id,update_id,chat_id,text,status,attempts FROM reply_outbox "
                    "WHERE status='pending' AND next_attempt_at<=? ORDER BY id LIMIT 1", (timestamp,))
                row = await cursor.fetchone()
                if row is None:
                    await db.commit()
                    return None
                cursor = await db.execute(
                    "UPDATE reply_outbox SET status='sending',attempts=attempts+1 "
                    "WHERE id=? AND status='pending'", (row['id'],))
                if cursor.rowcount != 1:
                    await db.rollback()
                    return None
                await db.commit()
                result = dict(row)
                result['status'] = 'sending'
                result['attempts'] += 1
                return result
            except Exception:
                await db.rollback()
                raise

    async def mark_outbox_sent(self, outbox_id: int, telegram_message_id: int) -> None:
        async with self._lock:
            db = self._conn()
            await db.execute(
                "UPDATE reply_outbox SET status='sent',telegram_message_id=?,last_error=NULL WHERE id=?",
                (telegram_message_id, outbox_id),
            )
            await db.commit()

    async def get_outbox_reply(self, outbox_id: int) -> dict | None:
        async with self._lock:
            cursor = await self._conn().execute("SELECT * FROM reply_outbox WHERE id=?", (outbox_id,))
            row = await cursor.fetchone()
            return dict(row) if row is not None else None

    async def retry_outbox_reply(self, outbox_id: int, *, error: str, delay: float,
                                 max_attempts: int, permanent: bool = False) -> str:
        async with self._lock:
            db = self._conn()
            await db.execute("BEGIN IMMEDIATE")
            try:
                cursor = await db.execute("SELECT attempts FROM reply_outbox WHERE id=?", (outbox_id,))
                row = await cursor.fetchone()
                if row is None:
                    await db.rollback()
                    raise ValueError("Outbox reply not found")
                status = ('failed' if permanent else
                           'unknown' if row['attempts'] >= max_attempts
                           else 'pending')
                await db.execute(
                    "UPDATE reply_outbox SET status=?,next_attempt_at=?,last_error=? WHERE id=?",
                    (status, time.time() + max(0, delay), error[:200], outbox_id),
                )
                await db.commit()
                return status
            except Exception:
                await db.rollback()
                raise

    async def get_history(self, user_id: int, chat_id: int, limit: int = 20) -> list[dict[str, str]]:
        async with self._lock:
            cur = await self._conn().execute(
                "SELECT role,content FROM (SELECT id,role,content FROM messages WHERE user_id=? AND chat_id=? ORDER BY id DESC LIMIT ?) ORDER BY id",
                (user_id, chat_id, limit),
            )
            return [dict(row) for row in await cur.fetchall()]

    async def clear_history(self, user_id: int, chat_id: int) -> None:
        async with self._lock:
            db = self._conn()
            await db.execute("DELETE FROM messages WHERE user_id=? AND chat_id=?", (user_id, chat_id))
            await db.commit()

    async def clear_user_data(self, user_id: int) -> None:
        """Delete every conversation, message, and memory belonging to one user."""
        async with self._lock:
            db = self._conn()
            await db.execute("DELETE FROM conversations WHERE user_id=?", (user_id,))
            # Defensive cleanup also removes records if an old database had FK enforcement off.
            await db.execute("DELETE FROM messages WHERE user_id=?", (user_id,))
            await db.execute("DELETE FROM memories WHERE user_id=?", (user_id,))
            await db.commit()

    async def add_memory(self, user_id: int, chat_id: int, content: str) -> None:
        async with self._lock:
            db = self._conn()
            await self._ensure_conversation(user_id, chat_id)
            await db.execute("INSERT INTO memories(user_id,chat_id,content) VALUES(?,?,?)", (user_id, chat_id, content))
            await db.commit()

    async def get_memories(self, user_id: int, chat_id: int) -> list[str]:
        async with self._lock:
            cur = await self._conn().execute(
                "SELECT content FROM memories WHERE user_id=? AND chat_id=? ORDER BY id", (user_id, chat_id))
            return [row[0] for row in await cur.fetchall()]

    async def reserve_ai_request(self, user_id: int, *, per_user_limit: int | None,
                                 global_limit: int, min_interval_seconds: float,
                                 now: float | None = None, update_id: int | None = None) -> str:
        """Atomically reserve one billable request and persistent rate-limit slot."""
        timestamp = time.time() if now is None else now
        day = datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()
        async with self._lock:
            db = self._conn()
            await db.execute("BEGIN IMMEDIATE")
            try:
                await db.execute("DELETE FROM daily_user_usage WHERE day < ?", (day,))
                await db.execute("DELETE FROM daily_global_usage WHERE day < ?", (day,))
                cursor = await db.execute(
                    "SELECT last_requested_at FROM user_request_clock WHERE user_id=?", (user_id,))
                row = await cursor.fetchone()
                if row is not None and timestamp - row[0] < min_interval_seconds:
                    await db.rollback()
                    return "rate_limited"

                cursor = await db.execute(
                    "SELECT requests FROM daily_user_usage WHERE user_id=? AND day=?", (user_id, day))
                user_row = await cursor.fetchone()
                if (per_user_limit is not None and user_row is not None
                        and user_row[0] >= per_user_limit):
                    await db.rollback()
                    return "user_daily_limit"

                cursor = await db.execute("SELECT requests FROM daily_global_usage WHERE day=?", (day,))
                global_row = await cursor.fetchone()
                if global_row is not None and global_row[0] >= global_limit:
                    await db.rollback()
                    return "global_daily_limit"

                await db.execute(
                    "INSERT INTO daily_user_usage(user_id,day,requests) VALUES(?,?,1) "
                    "ON CONFLICT(user_id,day) DO UPDATE SET requests=requests+1", (user_id, day))
                await db.execute(
                    "INSERT INTO daily_global_usage(day,requests) VALUES(?,1) "
                    "ON CONFLICT(day) DO UPDATE SET requests=requests+1", (day,))
                await db.execute(
                    "INSERT INTO user_request_clock(user_id,last_requested_at) VALUES(?,?) "
                    "ON CONFLICT(user_id) DO UPDATE SET last_requested_at=excluded.last_requested_at",
                    (user_id, timestamp),
                )
                if update_id is not None:
                    await db.execute(
                        "UPDATE inbound_updates SET generation_state='queued' "
                        "WHERE update_id=? AND generation_state='pending'",
                        (update_id,),
                    )
                await db.commit()
                return "ok"
            except Exception:
                await db.rollback()
                raise
