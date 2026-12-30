"""One-shot, preview-first roleplay check for Felix and Qwen3 32B."""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TextIO

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bot.ai_client import AIClient, AIUnavailableError, AITimeouts

TEST_MESSAGE = "Привет, Феликс. Ты всегда настолько уверен в себе или просто хочешь произвести впечатление?"
EXPECTED_MODEL = "qwen3-32b"
CORE_FILE = "Felix_Core.md"
CANON_FILE = "Felix_Canon.md"
CANON_SECTION_START = "### 5.1. Самовосприятие"
CANON_SECTION_END = "### 5.5. Деньги, работа и активы"


class RoleplayCheckError(Exception):
    pass


@dataclass(frozen=True)
class RoleplayPrompt:
    messages: list[dict[str, str]]
    loaded_files: tuple[str, ...]
    system_chars: int
    estimated_input_tokens: int


def _read_required(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise RoleplayCheckError(f"Не найден файл персонажа: {path.name}") from exc
    except OSError as exc:
        raise RoleplayCheckError(f"Не удалось прочитать файл персонажа: {path.name}") from exc


def build_prompt(character_dir: str | Path) -> RoleplayPrompt:
    folder = Path(character_dir)
    core_path = folder / CORE_FILE
    canon_path = folder / CANON_FILE
    core = _read_required(core_path)
    canon = _read_required(canon_path)

    start = canon.find(CANON_SECTION_START)
    end = canon.find(CANON_SECTION_END, start + len(CANON_SECTION_START)) if start >= 0 else -1
    if start < 0 or end < 0:
        raise RoleplayCheckError("В Felix_Canon.md не найдены ожидаемые разделы 5.1–5.4")
    canon_excerpt = canon[start:end].strip()
    system = (
        "Отыгрывай Феликса в основном Story World. Core ниже — главная инструкция личности; "
        "выдержка Canon — источник фактов. Не выдумывай биографию или отношения собеседника, "
        "не переключайся в AU и не превращай короткий вопрос в психологическую лекцию. "
        "Отвечай естественно, от лица Феликса, на русском.\n\n"
        "# FELIX CORE\n" + core + "\n\n"
        "# RELEVANT STORY WORLD CANON\n" + canon_excerpt
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": TEST_MESSAGE},
    ]
    total_chars = sum(len(item["content"]) for item in messages)
    return RoleplayPrompt(
        messages=messages,
        loaded_files=(CORE_FILE, CANON_FILE),
        system_chars=len(system),
        estimated_input_tokens=max(1, total_chars // 4),
    )


def preview_text(prompt: RoleplayPrompt, *, model: str | None, endpoint: str | None,
                 api_key_present: bool) -> str:
    return "\n".join((
        "Felix roleplay preview (API request not sent)",
        "Character files loaded: " + ", ".join(prompt.loaded_files),
        "Felix_Memory_Specification.md: not sent to the model (architecture reference only)",
        f"Model: {model or '(not set)'}",
        f"Endpoint: {endpoint or '(not set)'}",
        f"API key: {'configured' if api_key_present else 'missing'}",
        f"System message characters: {prompt.system_chars}",
        f"Approximate input tokens: {prompt.estimated_input_tokens} (rough estimate: characters / 4)",
        "Test message: " + TEST_MESSAGE,
    ))


async def send_once(prompt: RoleplayPrompt, *, api_key: str | None, endpoint: str | None,
                    model: str | None, timeouts: AITimeouts | None = None,
                    client_factory: Callable[..., AIClient] = AIClient) -> str:
    if not api_key:
        raise RoleplayCheckError("Не задан AI_API_KEY в .env")
    if not endpoint:
        raise RoleplayCheckError("Не задан AI_API_BASE_URL в .env")
    if (model or "").casefold() != EXPECTED_MODEL:
        raise RoleplayCheckError(f"Для этой проверки AI_MODEL должен быть {EXPECTED_MODEL}")
    ai = client_factory(test_mode=False, api_key=api_key, base_url=endpoint, model=model,
                        timeouts=timeouts or AITimeouts())
    try:
        result = await ai.stream_complete(prompt.messages, max_tokens=300)
        stats = f"prompt={result.prompt_tokens}, completion={result.completion_tokens}, total={result.total_tokens}"
        first = "недоступно" if result.time_to_first_chunk is None else f"{result.time_to_first_chunk:.3f} с"
        return (f"Ответ Феликса:\n{result.text}\n\nВремя до первого фрагмента: {first}"
                f"\nОбщее время генерации: {result.elapsed:.3f} с\nТокены: {stats}")
    except AIUnavailableError as exc:
        raise RoleplayCheckError(f"Запрос не выполнен ({exc.category}): {exc}") from exc
    finally:
        await ai.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="show prompt details only (default)")
    mode.add_argument("--send", action="store_true", help="send exactly one real model request")
    parser.add_argument("--character-dir", default=os.getenv("CHARACTER_DIR", str(PROJECT_ROOT / "character")))
    return parser.parse_args(argv)


async def async_main(argv: list[str] | None = None, *, environ: dict[str, str] | None = None,
                     output: TextIO | None = None, client_factory: Callable[..., AIClient] = AIClient) -> int:
    args = parse_args(argv)
    env = os.environ if environ is None else environ
    out = output or sys.stdout
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    # Explicit test mappings take precedence in unit tests; shell/.env values otherwise apply.
    if environ is None:
        env = os.environ
    try:
        prompt = build_prompt(args.character_dir)
        model = env.get("AI_MODEL")
        endpoint = env.get("AI_API_BASE_URL")
        key = env.get("AI_API_KEY")
        if not args.send:
            print(preview_text(prompt, model=model, endpoint=endpoint, api_key_present=bool(key)), file=out)
            if model and model.casefold() != EXPECTED_MODEL:
                print(f"Warning: expected AI_MODEL={EXPECTED_MODEL} for --send.", file=out)
            return 0
        result = await send_once(prompt, api_key=key, endpoint=endpoint, model=model,
                                 timeouts=AITimeouts(
                                     connect=float(env.get("AI_CONNECT_TIMEOUT", "20")),
                                     read=float(env.get("AI_READ_TIMEOUT", "180")),
                                     write=float(env.get("AI_WRITE_TIMEOUT", "30")),
                                     pool=float(env.get("AI_POOL_TIMEOUT", "20")),
                                 ),
                                 client_factory=client_factory)
        print(result, file=out)
        return 0
    except RoleplayCheckError as exc:
        print(f"Error: {exc}", file=sys.stderr if output is None else out)
        return 2


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = parse_args()
    if args.send:
        return asyncio.run(async_main(["--send", "--character-dir", args.character_dir]))

    # Keep the default preview completely synchronous: no event loop and no client
    # construction are needed unless --send was explicitly selected.
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    try:
        prompt = build_prompt(args.character_dir)
        model = os.getenv("AI_MODEL")
        endpoint = os.getenv("AI_API_BASE_URL")
        print(preview_text(prompt, model=model, endpoint=endpoint,
                           api_key_present=bool(os.getenv("AI_API_KEY"))))
        if model and model.casefold() != EXPECTED_MODEL:
            print(f"Warning: expected AI_MODEL={EXPECTED_MODEL} for --send.")
        return 0
    except RoleplayCheckError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
