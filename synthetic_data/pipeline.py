"""
Four-stage synthetic data generator orchestrating the prompts in
:mod:`synthetic_data.prompts` against a shared ``ResponsesLLMClient``.
"""

from __future__ import annotations

import asyncio
import random
import re
from pathlib import Path
from typing import Literal, Sequence

from tqdm.asyncio import tqdm as tqdm_async

from constants import DATA_DIR
from models.data_output_format import CompleteCIFOutput
from models.dataset import Transcript
from utils.llm_client import ResponsesLLMClient

from .prompts import (
    NARRATIVE_SYSTEM,
    RANDOM_CIF_SYSTEM,
    REVISE_CIF_SYSTEM,
    TRANSCRIPT_SYSTEM,
    narrative_user_message,
    random_cif_user_message,
    revise_cif_user_message,
    style_example_from_transcript,
    transcript_user_message,
)
from .sample import SyntheticSample
from .scenario import random_scenario

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]

# Per-stage reasoning effort. Hard-coded for now: generation-heavy stages
# ("random CIF", "narrative") need little thinking; reconciliation and
# long-form conversation generation benefit from a bit more.
# Only meaningful for reasoning models; no-op (or error) on non-reasoning ones.
_EFFORT_RANDOM_CIF: ReasoningEffort = "low"
_EFFORT_NARRATIVE: ReasoningEffort = "low"
_EFFORT_REVISE_CIF: ReasoningEffort = "low"
_EFFORT_TRANSCRIPT: ReasoningEffort = "low"

# Defensive: models sometimes echo the timestamp at the start of ``text``
# (e.g. ``"[0:00:05] Hi"``). Strip any such prefix so only spoken words remain.
_LEADING_TIMESTAMP = re.compile(
    r"""^\s*                   # leading whitespace
        (?:\[\s*)?             # optional opening bracket
        \d{1,2}:\d{2}(?::\d{2})?   # H:MM or H:MM:SS
        (?:\s*\])?             # optional closing bracket
        [\s\-:–—]*             # separators between timestamp and text
    """,
    re.VERBOSE,
)


def _clean_transcript(transcript: Transcript) -> Transcript:
    """Strip echoed timestamps from turn ``text`` and rebuild the speakers list."""
    cleaned_turns = []
    for t in transcript.transcript_turns:
        stripped = _LEADING_TIMESTAMP.sub("", t.text, count=1).strip()
        cleaned_turns.append(t.model_copy(update={"text": stripped}))

    order = ("advisor", "client1", "client2")
    present = {t.speaker for t in cleaned_turns}
    speakers = [s for s in order if s in present]
    return transcript.model_copy(
        update={"transcript_turns": cleaned_turns, "speakers": speakers},
    )


class SyntheticDataGenerator:
    """
    Orchestrates the four LLM calls that produce one :class:`SyntheticSample`.

    Args:
        model_name: OpenAI model for all four stages.
        llm: shared async client (pass one if you want to reuse its cache).
        use_cache: forwarded to ``ResponsesLLMClient.create`` per call.
        gt_transcripts_dir: directory containing ``.json`` transcripts used as
            style examples (defaults to ``data/gt_transcripts``).
        style_snippet_turns: number of turns to randomly sample from the
            chosen GT transcript as the style example.
    """

    def __init__(
        self,
        *,
        model_name: str = "gpt-5.4-mini",
        llm: ResponsesLLMClient | None = None,
        use_cache: bool = True,
        gt_transcripts_dir: Path | None = None,
        style_snippet_turns: int = 35,
        default_output_max_tokens: int = 128000,
    ) -> None:
        self._model_name = model_name
        self._llm = llm or ResponsesLLMClient()
        self._use_cache = use_cache
        self._gt_dir = gt_transcripts_dir or (DATA_DIR / "gt_transcripts")
        self._style_snippet_turns = style_snippet_turns
        self._style_pool: list[tuple[str, Transcript]] | None = None
        self._default_output_max_tokens = default_output_max_tokens
    # ---- internals -----------------------------------------------------

    def _style_pool_load(self) -> list[tuple[str, Transcript]]:
        if self._style_pool is not None:
            return self._style_pool
        paths = sorted(self._gt_dir.glob("*.json"))
        if not paths:
            raise FileNotFoundError(
                f"No GT transcripts in {self._gt_dir}. "
                "Run `uv run python scripts/build_gt_transcripts.py` first.",
            )
        pool: list[tuple[str, Transcript]] = []
        for p in paths:
            tr = Transcript.model_validate_json(p.read_text(encoding="utf-8"))
            pool.append((p.stem, tr))
        self._style_pool = pool
        return pool

    def _pick_style_example(self, rng: random.Random) -> tuple[str, str]:
        """Return ``(source_name, snippet_text)`` using ``rng`` for both pool and turn selection."""
        pool = self._style_pool_load()
        name, tr = rng.choice(pool)
        snippet = style_example_from_transcript(
            tr,
            selected_turn_counts=self._style_snippet_turns,
            rng=rng,
        )
        return name, snippet

    async def _parse(
        self,
        *,
        system: str,
        user: str,
        text_format: type,
        effort: ReasoningEffort,
    ):
        return await self._llm.create(
            use_cache=self._use_cache,
            model=self._model_name,
            instructions=system,
            input=[{"role": "user", "content": user}],
            text_format=text_format,
            reasoning={"effort": effort},
            max_output_tokens=self._default_output_max_tokens,
        )

    async def _text(
        self,
        *,
        system: str,
        user: str,
        effort: ReasoningEffort,
    ) -> str:
        out = await self._llm.create(
            use_cache=self._use_cache,
            model=self._model_name,
            instructions=system,
            input=[{"role": "user", "content": user}],
            reasoning={"effort": effort},
            max_output_tokens=self._default_output_max_tokens,
        )
        assert isinstance(out, str)
        return out

    # ---- public stages -------------------------------------------------

    async def generate_random_cif(
        self,
        scenario: dict[str, str],
    ) -> CompleteCIFOutput:
        result = await self._parse(
            system=RANDOM_CIF_SYSTEM,
            user=random_cif_user_message(scenario),
            text_format=CompleteCIFOutput,
            effort=_EFFORT_RANDOM_CIF,
        )
        assert isinstance(result, CompleteCIFOutput)
        return result

    async def generate_narrative(self, cif: CompleteCIFOutput) -> str:
        return await self._text(
            system=NARRATIVE_SYSTEM,
            user=narrative_user_message(cif),
            effort=_EFFORT_NARRATIVE,
        )

    async def revise_cif(
        self,
        cif: CompleteCIFOutput,
        narrative: str,
    ) -> CompleteCIFOutput:
        result = await self._parse(
            system=REVISE_CIF_SYSTEM,
            user=revise_cif_user_message(cif, narrative),
            text_format=CompleteCIFOutput,
            effort=_EFFORT_REVISE_CIF,
        )
        assert isinstance(result, CompleteCIFOutput)
        return result

    async def generate_transcript(
        self,
        cif: CompleteCIFOutput,
        narrative: str,
        style_example: str,
    ) -> Transcript:
        result = await self._parse(
            system=TRANSCRIPT_SYSTEM,
            user=transcript_user_message(cif, narrative, style_example),
            text_format=Transcript,
            effort=_EFFORT_TRANSCRIPT,
        )
        assert isinstance(result, Transcript)
        return result

    # ---- orchestrators -------------------------------------------------

    async def generate_sample(
        self,
        *,
        sample_id: str,
        seed: str | None = None,
    ) -> SyntheticSample:
        """
        Run all four stages for one sample.

        ``seed`` drives the RNG that both (a) samples the scenario
        skeleton (country, household, age, wealth, occupations) injected
        into the CIF prompt, and (b) picks the style-example snippet.
        Same seed + same models ⇒ reproducible sample.
        """
        effective_seed = seed if seed is not None else sample_id
        rng = random.Random(effective_seed)

        scenario = random_scenario(rng)
        cif_initial = await self.generate_random_cif(scenario)
        narrative = await self.generate_narrative(cif_initial)
        cif = await self.revise_cif(cif_initial, narrative)
        style_name, style_example = self._pick_style_example(rng)
        transcript = await self.generate_transcript(cif, narrative, style_example)

        return SyntheticSample(
            sample_id=sample_id,
            seed=effective_seed,
            model=self._model_name,
            scenario=scenario,
            narrative=narrative.strip(),
            cif_initial=cif_initial,
            cif=cif,
            transcript=transcript,
            style_example_source=style_name,
        )

    async def generate_batch(
        self,
        sample_specs: Sequence[tuple[str, str]],
        *,
        max_concurrency: int = 3,
        show_progress: bool = True,
        tqdm_desc: str = "synthetic_samples",
    ) -> list[SyntheticSample]:
        """
        Generate multiple samples concurrently with a tqdm progress bar.

        ``sample_specs`` is a sequence of ``(sample_id, seed)`` pairs. The
        four stages are *sequential within one sample* (each stage feeds the
        next), but different samples run in parallel up to ``max_concurrency``.
        The progress bar ticks once per completed sample (not per LLM call).
        """
        sem = asyncio.Semaphore(max(1, max_concurrency))

        async def _one(sid: str, sd: str) -> SyntheticSample:
            async with sem:
                return await self.generate_sample(sample_id=sid, seed=sd)

        tasks = [_one(sid, sd) for sid, sd in sample_specs]
        if show_progress:
            return await tqdm_async.gather(*tasks, total=len(tasks), desc=tqdm_desc)
        return await asyncio.gather(*tasks)


__all__ = ["SyntheticDataGenerator", "ReasoningEffort"]
