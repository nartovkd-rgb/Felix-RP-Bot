# Felix RP Bot

Telegram RP bot featuring Felix. The app uses aiogram long polling, SQLite, and the OpenAI Python SDK's asynchronous client for an OpenAI-compatible provider.

## Setup

1. Install Python 3.14 and project dependencies: ` .venv\Scripts\python.exe -m pip install -r requirements.txt`.
2. Copy `.env.example` to `.env` and set `TELEGRAM_BOT_TOKEN` for Telegram.
3. Keep `TEST_MODE=true` for a no-cost startup check. The bot stays private unless `BOT_PUBLIC=true` is set.
4. Start with `.venv\Scripts\python.exe main.py`.

## Closed Telegram test

`/start`, `/about`, and `/myid` work for everyone. `/myid` displays the sender's numeric Telegram user ID and never calls the model. With `BOT_PUBLIC=false`, AI chat is denied unless the sender's ID is in `BOT_ALLOWED_USER_IDS`. `/reset` deletes all conversations and memories belonging to that sender.

To receive real Qwen replies, set `TEST_MODE=false` manually after the owner ID and API settings have been verified. This project does not change `.env` automatically. With `TEST_MODE=true`, an allowed user receives local test replies and no provider call is made.

One accepted text message produces one AI request. Responses use SSE streaming and keep Telegram's typing indicator active during generation. Token usage is logged when returned; user text and API secrets are not logged. There are no automatic provider retries.

The AI context contains Felix Core and Story World sections from Felix Canon, scoped conversation history, and that chat's memory entries. The technical memory specification is not sent to the model, and AU Canon sections are excluded from the default Story World context.

## Public mode and request limits

Public access is opt-in. Set `BOT_PUBLIC=true` in the existing `.env` to allow any Telegram user to start a conversation. With `BOT_PUBLIC=false` (the default), only IDs in `BOT_ALLOWED_USER_IDS` may use AI. To let public users reach Qwen, also set `TEST_MODE=false` after checking the AI configuration. Do not enable both settings unless you intend to open a live AI-backed bot.

The initial limits are 5 AI requests per user per UTC day, 30 total per UTC day, at least 8 seconds between requests from one user, at most 2 concurrent AI calls, and at most 600 output tokens. Daily counters and each user's last-request time are stored in SQLite and survive restarts. A request reserves quota before calling AI; failed requests still count toward the daily caps, preventing retry loops or quota bypass. `/reset` deletes that user's conversations, messages, and memories but leaves budget counters in place.

Character and safety restrictions are included in the system prompt. They are not a hard moderation filter: a model can still produce an unsafe answer despite instructions. Treat this as a remaining launch blocker for an unrestricted public bot until a suitable output moderation layer is added and tested.

At startup the bot registers `/start`, `/reset`, and `/about` in Telegram's standard command menu. `/myid` is intentionally not registered in the public menu and never calls AI.

## Intelion AI API

Set `AI_API_KEY`, `AI_API_BASE_URL`, and `AI_MODEL` in `.env`. Intelion provides these OpenAI-compatible base URLs; choose the region for your account yourself:

- Russia: `https://rus.aiapi.intelion.cloud/v1`
- International: `https://int.aiapi.intelion.cloud/v1`

The model identifier is provider-defined and must be copied into `AI_MODEL`; this project does not assume an identifier for Qwen3 32B. The bot makes no AI request during startup.

Check configuration and, when supported, list available models without sending a chat completion:

```powershell
.venv\Scripts\python.exe scripts/check_ai_connection.py
```

Send exactly one short test completion (may incur a charge):

```powershell
.venv\Scripts\python.exe scripts/check_ai_connection.py --send-test
```

To enable real completions, set `TEST_MODE=false` after configuring and checking the provider values. Errors are surfaced as short categories; keys and conversation text are not written to application logs. No automatic retries are configured.

## Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

