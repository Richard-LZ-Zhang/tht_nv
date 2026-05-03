"""
Async OpenAI **Responses** API client with on-disk caching and batched calls.

- ``create(...)`` (no ``text_format``) calls ``responses.create`` and returns the \
  aggregated **output text** (``str``). The cache stores only that text.
- ``create(..., text_format=Model)`` calls ``responses.parse`` and returns an \
  instance of ``Model`` (``BaseModel``). The cache stores only \
  ``model.model_dump(mode="json", by_alias=True)``.
- ``create_embedding(...)`` calls ``embeddings.create`` and returns one \
  embedding (``list[float]``) for a single string input or a list of \
  embeddings for a list input. Each (model, text) pair is cached \
  independently so batches share cache hits.

Cache lives under ``DATA_DIR / "llm_cache"`` (see ``constants``).

Toy demo (needs ``OPENAI_API_KEY`` and network)::

    uv run python utils/llm_client.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Script bootstrap: ``constants`` lives at repo root; after import, use ``REPO_ROOT`` from there.
if str(_boot := Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(_boot))

import asyncio
import hashlib
import json
from typing import Any

from openai import AsyncOpenAI, NotGiven, Omit
from pydantic import BaseModel
from typing import TypeVar

T = TypeVar("T", bound=BaseModel)
from tqdm.asyncio import tqdm as tqdm_async

from constants import DATA_DIR, REPO_ROOT
from env import OPENAI_API_KEY

if _boot != REPO_ROOT:
    raise RuntimeError("utils/llm_client.py must be under the repository root (see constants.REPO_ROOT).")

# Bump when on-disk cache layout or hashing changes.
_CACHE_FORMAT_VERSION = 3


def _is_sentinel(val: object) -> bool:
    return isinstance(val, (NotGiven, Omit))


def _canonical_params(params: dict[str, Any]) -> dict[str, Any]:
    """Stable JSON-serializable dict for cache keys (drops SDK sentinels)."""
    out: dict[str, Any] = {}
    for key in sorted(params):
        val = params[key]
        if _is_sentinel(val) or val is None:
            continue
        if isinstance(val, type) and issubclass(val, BaseModel):
            out[key] = f"{val.__module__}.{val.__qualname__}"
            continue
        if isinstance(val, Path):
            out[key] = str(val.resolve())
            continue
        try:
            json.dumps(val, default=str)
            out[key] = val
        except TypeError:
            out[key] = str(val)
    return out


def _cache_key(params: dict[str, Any]) -> str:
    payload = {"v": _CACHE_FORMAT_VERSION, "params": _canonical_params(params)}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


class ResponsesLLMClient:
    """
    Thin async wrapper around ``client.responses.create`` with file caching and
    ``batch_create`` (asyncio + semaphore).
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        cache_dir: Path | None = None,
        enable_cache: bool = True,
        max_concurrency: int = 8,
    ) -> None:
        key = api_key or OPENAI_API_KEY
        if not key:
            raise ValueError(
                "Missing API key: pass api_key=... or set OPENAI_API_KEY in the environment / .env",
            )
        print(f"Using API key: {key}")
        self._client = AsyncOpenAI(api_key=key)
        self._enable_cache = enable_cache
        self._cache_dir = cache_dir if cache_dir is not None else DATA_DIR / "llm_cache"
        self._max_concurrency = max(1, max_concurrency)

    def _cache_path(self, key: str) -> Path:
        return self._cache_dir / f"{key}.json"

    async def create(
        self,
        *,
        use_cache: bool = True,
        text_format: type[T] | None = None,
        **kwargs: Any,
    ) -> str | T:
        """
        Without ``text_format``: call ``responses.create`` and return ``output_text`` (``str``).
        With ``text_format`` set to a Pydantic model class: call ``responses.parse`` and \
        return an instance of that model.

        Passes through remaining keyword arguments to the SDK (``model``, ``input``, \
        ``instructions``, ``reasoning``, …). Do not pass ``text_format`` inside \
        ``**kwargs`` — use the explicit parameter.
        """
        params: dict[str, Any] = {**kwargs}
        if text_format is not None:
            params["text_format"] = text_format

        cache_ok = use_cache and self._enable_cache
        key = _cache_key(params)
        path = self._cache_path(key)

        if cache_ok and path.is_file():
            blob = path.read_text(encoding="utf-8")
            if text_format is None:
                return json.loads(blob)
            return text_format.model_validate_json(blob)

        if text_format is not None:
            response = await self._client.responses.parse(
                text_format=text_format,
                **kwargs,
            )
            parsed = response.output_parsed
            if parsed is None:
                raise RuntimeError(
                    "responses.parse returned no parsed object (likely refusal or empty output).",
                )
            if cache_ok:
                # Use alias so SDK fields like ``schema`` (not ``schema_``) round-trip cleanly.
                _atomic_write_text(
                    path,
                    parsed.model_dump_json(by_alias=True),
                )
            return parsed  # type: ignore[return-value]

        response = await self._client.responses.create(**kwargs)
        text = response.output_text
        if cache_ok:
            _atomic_write_text(path, json.dumps(text, ensure_ascii=False))
        return text

    async def create_embedding(
        self,
        *,
        input: str | list[str],
        model: str = "text-embedding-3-small",
        use_cache: bool = True,
    ) -> list[float] | list[list[float]]:
        """
        Create one or more embeddings via ``client.embeddings.create``.

        Mirrors the OpenAI shape: returns a single ``list[float]`` for a string
        input and a ``list[list[float]]`` (in input order) for a list input.

        Cached per (model, text) so repeated texts across calls hit cache.
        """
        is_single = isinstance(input, str)
        inputs: list[str] = [input] if is_single else list(input)
        if not inputs:
            return [] if not is_single else []  # type: ignore[return-value]

        cache_ok = use_cache and self._enable_cache
        results: list[list[float] | None] = [None] * len(inputs)
        paths: list[Path] = []
        for i, text in enumerate(inputs):
            params = {"_kind": "embedding", "model": model, "input": text}
            key = _cache_key(params)
            path = self._cache_path(key)
            paths.append(path)
            if cache_ok and path.is_file():
                results[i] = json.loads(path.read_text(encoding="utf-8"))

        missing = [i for i, r in enumerate(results) if r is None]
        if missing:
            response = await self._client.embeddings.create(
                model=model,
                input=[inputs[i] for i in missing],
            )
            for j, idx in enumerate(missing):
                vec = list(response.data[j].embedding)
                results[idx] = vec
                if cache_ok:
                    _atomic_write_text(paths[idx], json.dumps(vec))

        if is_single:
            return results[0]  # type: ignore[return-value]
        return results  # type: ignore[return-value]

    async def batch_create(
        self,
        requests: list[dict[str, Any]],
        *,
        use_cache: bool = True,
        max_concurrency: int | None = None,
        show_progress: bool = True,
        tqdm_desc: str = "batch_create",
    ) -> list[Any]:
        """
        Run multiple ``create`` calls concurrently.

        Each element of ``requests`` is a dict of keyword arguments for ``create``,
        for example ``{"model": "gpt-4.1", "input": "Hello"}`` or
        ``{"model": "gpt-4.1", "input": "...", "text_format": MyModel}``.
        Returns a list (same order as ``requests``) of strings or model instances.
        Progress is shown with ``tqdm`` by default.
        """
        if not requests:
            return []

        sem = asyncio.Semaphore(max_concurrency if max_concurrency is not None else self._max_concurrency)

        async def _one(params: dict[str, Any]) -> Any:
            async with sem:
                p = dict(params)
                tf = p.pop("text_format", None)
                return await self.create(
                    use_cache=use_cache,
                    text_format=tf,
                    **p,
                )

        tasks = [_one(p) for p in requests]
        if show_progress:
            return await tqdm_async.gather(
                *tasks,
                total=len(tasks),
                desc=tqdm_desc,
            )
        return await asyncio.gather(*tasks)


_TOY_MODEL = "gpt-5.4-mini"


class _ToyEvent(BaseModel):
    name: str
    date: str
    participants: list[str]


async def toy_example() -> None:
    """
    Minimal live calls covering ``create`` (text), ``text_format`` (parse), and \
    ``batch_create`` (with tqdm). Requires ``OPENAI_API_KEY`` and outbound HTTPS.
    """
    if not OPENAI_API_KEY:
        print(
            "Skipping toy_example: set OPENAI_API_KEY or add it to .env, then run:\n"
            "  uv run python utils/llm_client.py",
        )
        return

    client = ResponsesLLMClient(max_concurrency=2)

    one = await client.create(
        model=_TOY_MODEL,
        input="Reply with exactly one word: pong",
    )
    assert isinstance(one, str)
    print("create (text):", one.strip())

    parsed = await client.create(
        model=_TOY_MODEL,
        input=[
            {"role": "system", "content": "Extract the event information."},
            {
                "role": "user",
                "content": "Alice and Bob are going to a science fair on Friday.",
            },
        ],
        text_format=_ToyEvent,
    )
    assert isinstance(parsed, _ToyEvent)
    print("text_format parse:", parsed)

    batch = await client.batch_create(
        [
            {"model": _TOY_MODEL, "input": "Output only the digit 7."},
            {"model": _TOY_MODEL, "input": "Output only the digit 8."},
        ],
        max_concurrency=2,
        tqdm_desc="toy_batch",
    )
    print("batch_create texts:", [t.strip() for t in batch])


def main() -> None:
    asyncio.run(toy_example())


if __name__ == "__main__":
    main()


__all__ = [
    "ResponsesLLMClient",
    "main",
    "toy_example",
]
