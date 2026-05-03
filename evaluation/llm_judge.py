"""
LLM-based section judge for ``CompleteCIFOutput`` evaluations.

The :class:`Evaluator` calls this judge on sections whose field-score
average is below ``1.0``. The judge is shown:

- the section name,
- the parser's output for that section (as JSON),
- the ground-truth CIF for that section (as JSON),
- the full transcript (as rendered by :meth:`Transcript.to_text`),

and returns a list of :class:`LlmJudgeReportedIssue` describing only the
*real* differences (hallucinations or missed transcript-grounded facts) —
i.e. it deliberately ignores differences that can be reasonably inferred
either from the transcript or from other fields on the side that omits it.

One LLM call per (section) with ``responses.parse``. Calls flow through
``ResponsesLLMClient`` and are cached identically to everything else.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from models.dataset import Transcript
from utils.llm_client import ResponsesLLMClient

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]


# --- Result models -----------------------------------------------------------


class LlmJudgeReportedIssue(BaseModel):
    """One mistake flagged by the LLM judge for a single section."""

    section: str = Field(
        ...,
        description="Section label this issue belongs to, e.g. ``incomes`` or "
        "``health_client_1`` (matches ``EvaluationResult.section_averages``).",
    )
    explanation: str = Field(
        ...,
        description="Short natural-language description of why this counts "
        "as a mistake, grounded in the transcript.",
    )


class _LlmJudgeSectionReport(BaseModel):
    """Schema the LLM must produce for one section."""

    issues: list[LlmJudgeReportedIssue] = Field(default_factory=list)


# --- Prompt ------------------------------------------------------------------


_JUDGE_SYSTEM = """You are an evaluation judge for a Customer Information Form \
(CIF) extraction pipeline.

You are given, for ONE section of the form:
- the parser's **output** for that section (JSON),
- the **ground-truth** (GT) for that section (JSON),
- the full advisor–client **transcript** (verbatim dialogue).

Your job is to identify *real* mistakes. The transcript is the ultimate source \
of truth. Compare the output to the GT and decide, for each difference, whether \
it is a mistake.

Count as ONE mistake:
- GT contains a field value that is reasonable and grounded in the transcript, \
but the output is missing it (and it cannot be reasonably inferred from other \
output fields).
- The output contains a value that the GT does not, and this value is clearly \
wrong or hallucinated (not supported anywhere in the transcript).

Do NOT count as a mistake:
- The output omits something the GT has, but that something can be reasonably \
inferred from the transcript and from other fields already in the output. \
Example: GT includes ``marital_status = "Married"`` because both clients are \
present; the output omits it but still has client_1 and client_2 populated — \
this is fine.
- The output includes something the GT does not, and this information is not explicitly mentioned in the transcript, \
    but that something can be reasonably inferred from the transcript and from other fields. Example: the \
output fills ``country_domiciled = "UK"`` because the address is in Manchester; \
if GT leaves it empty, do NOT flag this.
- Phrasing / casing / trivial normalization differences that mean the same \
thing (e.g. "Full-time employed" vs "employed full-time", "Mr" vs "Mrs" \
conflicts on the ``title`` field, or minor punctuation).
- Differences on list rows that are clearly just row-matching artifacts (same \
fact split across two rows vs one, etc.), unless the factual content is wrong.
Special rules:
- Do not flag differences in the "priority" field as mistakes unless the transcript explicitly mentions priority, since this field is too subjective.
- For "known names", it is acceptable for the output to omit or infer this field if it matches the person's first name; do not count this as a mistake; 
  however, if the known names is different from the first name, the output has to specify it or it is a mistake.
- For real estate mortgages, it is acceptable for the value to appear in either the housing expenses section or the loan repayments section (but not both), as long as the information is correct and grounded in the transcript.

Output format:
- Return a list of ``issues``. Each issue has a ``section`` field (use the \
section name you were given) and an ``explanation`` field (one or two \
sentences describing the mistake, citing the transcript where possible).
- If there are NO real mistakes for this section, return an empty list.
- Be conservative — do not invent issues; each issue must be a concrete \
disagreement with the transcript.
"""


def _section_user_message(
    *,
    section: str,
    output_section: Any,
    gt_section: Any,
    transcript_text: str,
) -> str:
    
    message = (
        f"Section under review: `{section}`\n\n"
        "<output_section>\n"
        f"{json.dumps(output_section, indent=2, ensure_ascii=False, default=str)}\n"
        "</output_section>\n\n"
        "<gt_section>\n"
        f"{json.dumps(gt_section, indent=2, ensure_ascii=False, default=str)}\n"
        "</gt_section>\n\n"
        "<transcript>\n"
        f"{transcript_text}\n"
        "</transcript>\n"
    )
    return message


# --- Judge -------------------------------------------------------------------


class LlmJudge:
    """
    Per-section LLM judge. Disabled when constructed with ``model_name=None``.

    Args:
        model_name: OpenAI model id, or ``None`` to disable the judge.
        llm: shared async client (reuses its on-disk cache).
        reasoning_effort: optional reasoning effort (only meaningful for
            reasoning models).
        use_cache: forwarded to :meth:`ResponsesLLMClient.create`.
        max_concurrency: max in-flight judge calls per ``judge_sections``
            invocation (covers all sections of one sample).
    """

    def __init__(
        self,
        *,
        model_name: str | None = "gpt-5-mini",
        llm: ResponsesLLMClient | None = None,
        reasoning_effort: ReasoningEffort | None = "low",
        use_cache: bool = True,
        max_concurrency: int = 8,
    ) -> None:
        self._model_name = model_name
        self._llm = llm or (ResponsesLLMClient() if model_name else None)
        self._reasoning_effort = reasoning_effort
        self._use_cache = use_cache
        self._max_concurrency = max(1, max_concurrency)

    @property
    def enabled(self) -> bool:
        return self._model_name is not None and self._llm is not None

    @property
    def model_name(self) -> str | None:
        return self._model_name

    async def judge_section(
        self,
        *,
        section: str,
        output_section: Any,
        gt_section: Any,
        transcript: Transcript,
    ) -> list[LlmJudgeReportedIssue]:
        """Run the judge for a single section. Returns ``[]`` when disabled."""
        if not self.enabled:
            return []
        assert self._llm is not None  # narrow for type checker
        kwargs: dict[str, Any] = {
            "model": self._model_name,
            "instructions": _JUDGE_SYSTEM,
            "input": [
                {
                    "role": "user",
                    "content": _section_user_message(
                        section=section,
                        output_section=output_section,
                        gt_section=gt_section,
                        transcript_text=transcript.to_text(),
                    ),
                },
            ],
            "text_format": _LlmJudgeSectionReport,
        }
        if self._reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": self._reasoning_effort}

        report = await self._llm.create(use_cache=self._use_cache, **kwargs)
        if not isinstance(report, _LlmJudgeSectionReport):
            raise RuntimeError(
                "LLM judge did not return a parsed _LlmJudgeSectionReport",
            )
        return [
            issue.model_copy(update={"section": section})
            for issue in report.issues
        ]

    async def judge_sections(
        self,
        *,
        sections: list[tuple[str, Any, Any]],
        transcript: Transcript,
    ) -> list[LlmJudgeReportedIssue]:
        """
        Run the judge for multiple sections in parallel.

        ``sections`` is a list of ``(section_name, output_section, gt_section)``
        triples. Returns the flattened list of issues across every section,
        preserved in input order (section-major).
        """
        if not self.enabled or not sections:
            return []

        sem = asyncio.Semaphore(self._max_concurrency)

        async def _one(name: str, ov: Any, gv: Any) -> list[LlmJudgeReportedIssue]:
            async with sem:
                return await self.judge_section(
                    section=name,
                    output_section=ov,
                    gt_section=gv,
                    transcript=transcript,
                )

        results = await asyncio.gather(
            *(_one(name, ov, gv) for name, ov, gv in sections),
        )
        return [issue for chunk in results for issue in chunk]


__all__ = [
    "LlmJudge",
    "LlmJudgeReportedIssue",
    "ReasoningEffort",
]
