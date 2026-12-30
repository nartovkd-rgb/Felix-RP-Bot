from database.store import Store


class Memory:
    """Persistence facade; long-term memory entries are currently explicit/manual."""
    def __init__(self, store: Store):
        self.store = store

    async def record_turn(self, user_id: int, chat_id: int, user_text: str, assistant_text: str) -> None:
        await self.store.add_message(user_id, chat_id, "user", user_text)
        await self.store.add_message(user_id, chat_id, "assistant", assistant_text)

    async def clear(self, user_id: int, chat_id: int) -> None:
        await self.store.clear_history(user_id, chat_id)

    async def clear_user(self, user_id: int) -> None:
        await self.store.clear_user_data(user_id)
