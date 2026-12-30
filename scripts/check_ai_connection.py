"""Check Intelion's OpenAI-compatible API without sending chat by default."""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

from dotenv import load_dotenv

from bot.ai_client import AIClient, AIUnavailableError


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send-test", action="store_true", help="send one short, billable chat completion")
    args = parser.parse_args()
    load_dotenv()
    required = ("AI_API_KEY", "AI_API_BASE_URL", "AI_MODEL")
    missing = [name for name in required if not os.getenv(name, "").strip()]
    if missing:
        print("Missing required environment variables: " + ", ".join(missing), file=sys.stderr)
        return 2

    client = AIClient(test_mode=False, api_key=os.environ["AI_API_KEY"],
                      base_url=os.environ["AI_API_BASE_URL"], model=os.environ["AI_MODEL"])
    try:
        print("Checking API model-list endpoint...")
        try:
            models = await client.list_models()
            if models:
                print("Available models:")
                for model_id in models:
                    print(f" - {model_id}")
                found = client.model in models
                print(f"Configured AI_MODEL is {'available' if found else 'not in the returned list'}.")
            else:
                print("The API returned an empty model list.")
        except AIUnavailableError as exc:
            print(f"Model listing unavailable ({exc.category}): {exc}")
            print("Some compatible providers do not expose /models; a short request can still verify chat access.")

        if args.send_test:
            print("Sending one short test request...")
            try:
                result = await client.complete([{"role": "user", "content": "Reply with: API connection works."}])
            except AIUnavailableError as exc:
                print(f"Test request failed ({exc.category}): {exc}", file=sys.stderr)
                return 1
            print("Response: " + result.text)
            print(f"Tokens: prompt={result.prompt_tokens}, completion={result.completion_tokens}, total={result.total_tokens}")
        else:
            print("No chat completion sent. Use --send-test to send one short request.")
        return 0
    finally:
        await client.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
