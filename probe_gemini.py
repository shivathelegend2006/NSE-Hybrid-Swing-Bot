"""Phase 2 Gemini connectivity and credential probe."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic_ai import Agent

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "google:gemini-4-hydrogen"


def main() -> None:
    """Load .env, ping the configured Gemini model, and print usage."""
    load_dotenv(dotenv_path=BASE_DIR / ".env")
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    print(f"Probing model: {model_name}")

    try:
        agent = Agent(model_name)
        result = agent.run_sync("Reply with exactly: PING_OK")
        print(f"Reply: {result.output}")
        print(f"Usage: {result.usage}")
    except Exception as exc:
        print(f"[ERROR] Gemini probe failed ({type(exc).__name__}): {exc}")


if __name__ == "__main__":
    main()
