"""
Read repo-local settings from ``.env`` directly (no process env fallback).

``dotenv_values`` parses the file into a plain dict without mutating
``os.environ``, so a value picked up here is unambiguously the one written
in ``<repo-root>/.env`` — not something leaked in from the shell, CI, or
another tool. Returns ``None`` when the file or key is missing.
"""

from __future__ import annotations

from pathlib import Path

from dotenv import dotenv_values

_ROOT = Path(__file__).resolve().parent
_ENV_FILE = _ROOT / ".env"

_ENV_VALUES: dict[str, str | None] = dict(dotenv_values(_ENV_FILE))

OPENAI_API_KEY: str | None = _ENV_VALUES.get("OPENAI_API_KEY")
