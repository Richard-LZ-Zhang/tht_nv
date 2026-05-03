"""Single-shot LLM parser: system instructions + structured parse → ``CompleteCIFOutput``.

Run a demo against the ground-truth transcripts (needs ``OPENAI_API_KEY``)::

    uv run python parser/vanilla.py
    uv run python parser/vanilla.py --model gpt-4o-mini --reasoning-effort medium
"""

from __future__ import annotations

import sys
from pathlib import Path

# Script bootstrap so ``python parser/vanilla.py`` works without ``-m``.
if str(_boot := Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(_boot))

import argparse
import asyncio
from typing import Any, Literal, cast

from constants import REPO_ROOT
from models.data_output_format import CompleteCIFOutput
from models.dataset import Transcript
from parser.base import BaseCIFParser
from utils.llm_client import ResponsesLLMClient

if _boot != REPO_ROOT:
    raise RuntimeError("parser/vanilla.py must be under the repository root (see constants.REPO_ROOT).")

GT_TRANSCRIPTS_DIR = REPO_ROOT / "dataset" / "gt_transcripts"

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]


def _system_instructions() -> str:
    return """You extract structured **Customer Information Form (CIF)** data from \
adviser–client **fact-find** call transcripts.

Behavior:
- Map anything stated in the transcript into the correct fields. Use empty strings, \
empty lists, or omit optional object fields when information is not present or unclear.
- Preserve meaning; do not invent specific numbers, names, or institutions not supported \
by the dialogue.
- Speaker labels in the transcript (advisor, client1, client2) identify who said what; \
use that to attribute facts to the right person where the schema asks (e.g. client 1 vs 2).
- Output must conform to the provided structured schema.

Field conventions (must follow exactly):
- ``owner`` on list rows (``incomes``, ``expenses.loan_repayments``, \
``expenses.housing_expenses``, ``pensions``, ``savings_and_investments``) is one \
of the literal strings ``"client1"``, ``"client2"``, or ``"joint"`` — \
all lowercase, no space, no digits-with-spaces, never a person's name. \
Use ``"joint"`` when both clients share the item; use ``"client1"`` / \
``"client2"`` when it belongs to a single client (matching the speaker \
- ``value`` on income, expense, pension, savings and investment rows should \
    include the currency symbol and commas, e.g. ``£4,150`` or ``$6,200``.
- For the "
"""


def _user_message(transcript: Transcript) -> str:
    return (
        "Extract the CIF fields from the following transcript.\n\n"
        "<transcript>\n"
        f"{transcript.to_text()}\n"
        "</transcript>"
    )


class VanillaParser(BaseCIFParser):
    """
    One Responses API call per transcript using ``responses.parse`` with \
    ``text_format=CompleteCIFOutput`` (structured output via the SDK helper).
    """

    def __init__(
        self,
        *,
        model_name: str,
        reasoning_effort: ReasoningEffort | None = None,
        llm: ResponsesLLMClient | None = None,
        use_cache: bool = False,
    ) -> None:
        self._model_name = model_name
        self._reasoning_effort = reasoning_effort
        self._llm = llm or ResponsesLLMClient()
        self._use_cache = use_cache

    def _responses_kwargs(self, transcript: Transcript) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._model_name,
            "instructions": _system_instructions(),
            "input": [
                {"role": "user", "content": _user_message(transcript)},
            ],
            "text_format": CompleteCIFOutput,
        }
        if self._reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": self._reasoning_effort}
        return kwargs

    async def parse_transcript(self, transcript: Transcript) -> CompleteCIFOutput:
        result = await self._llm.create(
            use_cache=self._use_cache,
            **self._responses_kwargs(transcript),
        )
        if not isinstance(result, CompleteCIFOutput):
            raise RuntimeError(
                "Expected CompleteCIFOutput from ResponsesLLMClient.create when text_format is set.",
            )
        return result

    async def batch_parse_transcript(
        self,
        transcripts: list[Transcript],
    ) -> list[CompleteCIFOutput]:
        """
        Build one ``create(...)`` request per transcript and dispatch them via
        :meth:`ResponsesLLMClient.batch_create`.

        Going through ``batch_create`` is what makes ``ResponsesLLMClient``'s
        ``max_concurrency`` semaphore actually apply to parser calls (plain
        ``create`` is unbounded). It also gives us a free tqdm progress bar.
        """
        if not transcripts:
            return []

        requests: list[dict[str, Any]] = [
            self._responses_kwargs(t) for t in transcripts
        ]
        results = await self._llm.batch_create(
            requests,
            use_cache=self._use_cache,
            tqdm_desc=f"parse[{self._model_name}]",
        )
        for i, r in enumerate(results):
            if not isinstance(r, CompleteCIFOutput):
                raise RuntimeError(
                    f"batch_create returned {type(r).__name__} for request {i}; "
                    "expected CompleteCIFOutput (text_format was set).",
                )
        return cast(list[CompleteCIFOutput], results)


def _load_gt_transcripts() -> list[tuple[str, Transcript]]:
    """Load ``dataset/gt_transcripts/*.json`` into ``(stem, Transcript)`` pairs, sorted by name."""
    paths = sorted(GT_TRANSCRIPTS_DIR.glob("*.json"))
    if not paths:
        raise FileNotFoundError(
            f"No transcripts in {GT_TRANSCRIPTS_DIR}. "
            "Run `uv run python scripts/build_gt_transcripts.py` first.",
        )
    return [(p.stem, Transcript.model_validate_json(p.read_text(encoding="utf-8"))) for p in paths]


async def _amain(model: str, reasoning_effort: ReasoningEffort | None) -> None:
    pairs = _load_gt_transcripts()
    parser = VanillaParser(
        model_name=model,
        reasoning_effort=reasoning_effort,
        use_cache=True,
    )
    print(
        f"Parsing {len(pairs)} transcript(s) with VanillaParser "
        f"(model={model}, reasoning_effort={reasoning_effort})",
    )
    cifs = await parser.batch_parse_transcript([t for _, t in pairs])
    for (stem, transcript), cif in zip(pairs, cifs):
        print("=" * 72)
        print(f"# {stem}  (turns={len(transcript.transcript_turns)}, speakers={transcript.speakers})")
        print(cif.model_dump_json(indent=2, by_alias=True))


def main() -> None:
    cli = argparse.ArgumentParser(description="VanillaParser demo on dataset/gt_transcripts/.")
    cli.add_argument("--model", default="gpt-4o-mini", help="Model name (default: gpt-4o-mini).")
    cli.add_argument(
        "--reasoning-effort",
        choices=["none", "minimal", "low", "medium", "high", "xhigh"],
        default=None,
        help="Optional reasoning effort (only meaningful for reasoning models).",
    )
    args = cli.parse_args()
    asyncio.run(_amain(args.model, args.reasoning_effort))


if __name__ == "__main__":
    main()
