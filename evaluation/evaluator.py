"""
Evaluator for ``CompleteCIFOutput`` against a ground-truth ``CompleteCIFOutput``.

Given a metric definition (see ``metric_definition.METRIC_DEFINITION``) the
evaluator walks every leaf field, scores it with either ``exact_match`` (1.0
if normalized strings agree) or ``embedding`` (cosine similarity between OpenAI
embeddings, with empty-vs-empty treated as 1.0 and empty-vs-nonempty as 0.0),
and returns an ``EvaluationResult`` with per-field scores plus aggregates.
Fields tagged ``"ignore"`` in the metric definition are skipped entirely —
they don't produce a ``FieldScore`` and don't move any aggregate or
section-average.

For list sections (``incomes``, ``dependants``, …) rows are paired greedily
using key fields from ``LIST_ALIGNMENT_KEYS``; unpaired ground-truth rows are
recorded as misses (output ``None``) and unpaired output rows as extras
(ground truth ``None``). Either side scores 0 for non-empty fields.

All embedding lookups for one ``evaluate(...)`` call are batched into a
single ``ResponsesLLMClient.create_embedding`` request so cost stays bounded.

When the caller passes a ``Transcript`` and an :class:`~evaluation.llm_judge.LlmJudge`
is configured, each section whose field-score average is below 1.0 is
re-reviewed by the LLM judge (see ``llm_judge.py``). Issues it returns are
attached to the :class:`EvaluationResult` together with a count.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

from pydantic import BaseModel, Field

from models.data_output_format import CompleteCIFOutput
from models.dataset import Transcript
from utils.llm_client import ResponsesLLMClient

from .llm_judge import LlmJudge, LlmJudgeReportedIssue
from .metric_definition import LIST_ALIGNMENT_KEYS, METRIC_DEFINITION, MetricName


# --- Result models -------------------------------------------------------------


class FieldScore(BaseModel):
    """Single leaf-field comparison."""

    path: str
    metric: MetricName
    score: float
    output_value: str | None = None
    gt_value: str | None = None


class EvaluationResult(BaseModel):
    """Per-field scores plus simple aggregates + LLM-judge roll-up."""

    field_scores: list[FieldScore] = Field(default_factory=list)
    overall: float = 0.0
    exact_match_avg: float = 0.0
    embedding_avg: float = 0.0
    section_averages: dict[str, float] = Field(default_factory=dict)
    llm_judge_issues: list[LlmJudgeReportedIssue] = Field(
        default_factory=list,
        description="Per-section issues flagged by the LLM judge (empty when "
        "the judge is disabled or every section already scored 1.0).",
    )
    llm_judge_reported_mistakes: int = Field(
        default=0,
        description="Number of issues in ``llm_judge_issues`` (cached count).",
    )

    def by_metric(self, metric: MetricName) -> list[FieldScore]:
        return [s for s in self.field_scores if s.metric == metric]


# --- Helpers -------------------------------------------------------------------


def _normalize(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def _exact_match(out_val: Any, gt_val: Any) -> float:
    return 1.0 if _normalize(out_val) == _normalize(gt_val) else 0.0


def _cosine(u: list[float], v: list[float]) -> float:
    dot = sum(a * b for a, b in zip(u, v, strict=False))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return dot / (nu * nv)


def _attr_path(obj: Any, dotted: str) -> Any:
    """Resolve a dotted attribute path on a Pydantic model; ``None``-safe."""
    cur = obj
    for part in dotted.split("."):
        if cur is None:
            return None
        cur = getattr(cur, part, None)
    return cur


def _section_label(path: str) -> str:
    """Top-level section label for aggregation (strips row/field suffixes)."""
    head = path.split(".", 1)[0]
    return head.split("[", 1)[0]


def _align_rows(
    out_list: list[Any],
    gt_list: list[Any],
    key_fields: tuple[str, ...],
) -> tuple[list[tuple[Any, Any]], list[Any], list[Any]]:
    """Greedy alignment of two row lists by exact-match on ``key_fields``.

    Rows whose key tuple is fully empty fall back to first-available pairing so
    we don't leave them unmatched purely because the parser omitted the key.
    """
    remaining = list(range(len(out_list)))
    matched: list[tuple[Any, Any]] = []
    unmatched_gt: list[Any] = []

    def _key(row: Any) -> tuple[str, ...]:
        return tuple(_normalize(getattr(row, k, None)) for k in key_fields)

    for gt_row in gt_list:
        gkey = _key(gt_row)
        target_idx: int | None = None
        if any(gkey):
            for oi in remaining:
                if _key(out_list[oi]) == gkey:
                    target_idx = oi
                    break
        if target_idx is None and not any(gkey) and remaining:
            target_idx = remaining[0]

        if target_idx is not None:
            remaining.remove(target_idx)
            matched.append((out_list[target_idx], gt_row))
        else:
            unmatched_gt.append(gt_row)

    unmatched_out = [out_list[i] for i in remaining]
    return matched, unmatched_gt, unmatched_out


def _stringify(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return str(value)


def _section_payload(cif: CompleteCIFOutput, section: str) -> Any:
    """
    Resolve a ``section_averages`` key to the corresponding slice of ``cif``
    as a JSON-ready Python value. Keys are the top-level attribute names
    produced by :func:`_section_label` (e.g. ``"client_1"``, ``"expenses"``,
    ``"incomes"``, ``"objectives"``).
    """
    attr = getattr(cif, section, None)
    if attr is None:
        return None
    if isinstance(attr, BaseModel):
        return attr.model_dump(mode="json", by_alias=True)
    if isinstance(attr, list):
        return [
            item.model_dump(mode="json", by_alias=True) if isinstance(item, BaseModel) else item
            for item in attr
        ]
    return attr


# --- Evaluator -----------------------------------------------------------------


class Evaluator:
    """
    Compare a parser's ``CompleteCIFOutput`` to a ground-truth ``CompleteCIFOutput``.

    Args:
        embedding_model: OpenAI embedding model id used for ``embedding`` metrics.
        metric_definition: optional override of ``METRIC_DEFINITION``.
        llm: optional shared ``ResponsesLLMClient`` (reuses its on-disk cache).
        llm_judge: optional :class:`LlmJudge`. When supplied (and a transcript
            is passed to :meth:`evaluate`), sections whose field-score average
            is below ``1.0`` are re-reviewed by the judge and any reported
            issues are attached to the result. Pass ``None`` to disable the
            judge even when a transcript is provided.
    """

    def __init__(
        self,
        *,
        embedding_model: str = "text-embedding-3-small",
        metric_definition: dict[str, Any] | None = None,
        llm: ResponsesLLMClient | None = None,
        llm_judge: LlmJudge | None = None,
    ) -> None:
        self._embedding_model = embedding_model
        self._metric_definition = metric_definition if metric_definition is not None else METRIC_DEFINITION
        self._llm = llm or ResponsesLLMClient()
        self._llm_judge = llm_judge

    @property
    def embedding_model(self) -> str:
        return self._embedding_model

    @property
    def llm_judge(self) -> LlmJudge | None:
        return self._llm_judge

    async def evaluate(
        self,
        output_cif: CompleteCIFOutput,
        gt_cif: CompleteCIFOutput,
        *,
        transcript: Transcript | None = None,
    ) -> EvaluationResult:
        # 1) Walk the metric definition and collect (path, metric, out, gt) leaves.
        leaves: list[tuple[str, MetricName, Any, Any]] = list(
            self._collect_leaves(output_cif, gt_cif),
        )

        # 2) Embed all unique non-empty texts referenced by `embedding` leaves.
        embed_texts: set[str] = set()
        for _, metric, ov, gv in leaves:
            if metric != "embedding":
                continue
            ov_n, gv_n = _normalize(ov), _normalize(gv)
            if ov_n:
                embed_texts.add(ov_n)
            if gv_n:
                embed_texts.add(gv_n)

        embeddings: dict[str, list[float]] = {}
        if embed_texts:
            ordered = sorted(embed_texts)
            vectors = await self._llm.create_embedding(
                input=ordered,
                model=self._embedding_model,
            )
            assert isinstance(vectors, list) and (not vectors or isinstance(vectors[0], list))
            embeddings = dict(zip(ordered, vectors, strict=True))  # type: ignore[arg-type]

        # 3) Score each leaf.
        field_scores: list[FieldScore] = []
        for path, metric, ov, gv in leaves:
            if metric == "exact_match":
                score = _exact_match(ov, gv)
            elif metric == "embedding":
                score = self._embedding_score(ov, gv, embeddings)
            else:
                raise ValueError(f"Unknown metric {metric!r} at {path}")
            field_scores.append(
                FieldScore(
                    path=path,
                    metric=metric,
                    score=score,
                    output_value=_stringify(ov),
                    gt_value=_stringify(gv),
                ),
            )

        result = self._aggregate(field_scores)

        # 4) Optional per-section LLM judge on sections that aren't already perfect.
        if transcript is not None and self._llm_judge is not None and self._llm_judge.enabled:
            issues = await self._run_llm_judge(
                output_cif=output_cif,
                gt_cif=gt_cif,
                transcript=transcript,
                section_averages=result.section_averages,
            )
            result.llm_judge_issues = issues
            result.llm_judge_reported_mistakes = len(issues)

        return result

    # ---- internals -----------------------------------------------------------

    def _collect_leaves(
        self,
        output_cif: CompleteCIFOutput,
        gt_cif: CompleteCIFOutput,
    ) -> Iterable[tuple[str, MetricName, Any, Any]]:
        for section, spec in self._metric_definition.items():
            out_obj = _attr_path(output_cif, section)
            gt_obj = _attr_path(gt_cif, section)

            if isinstance(spec, str):
                if spec == "ignore":
                    continue
                yield section, spec, out_obj, gt_obj  # type: ignore[misc]
                continue

            if not isinstance(spec, dict):
                raise TypeError(
                    f"metric_definition[{section!r}] must be str or dict, got {type(spec).__name__}",
                )

            if isinstance(out_obj, list) or isinstance(gt_obj, list):
                yield from self._list_leaves(section, spec, out_obj or [], gt_obj or [])
            else:
                yield from self._object_leaves(section, spec, out_obj, gt_obj)

    @staticmethod
    def _object_leaves(
        section: str,
        spec: dict[str, MetricName],
        out_obj: Any,
        gt_obj: Any,
    ) -> Iterable[tuple[str, MetricName, Any, Any]]:
        for fname, fmetric in spec.items():
            if fmetric == "ignore":
                continue
            ov = getattr(out_obj, fname, None) if out_obj is not None else None
            gv = getattr(gt_obj, fname, None) if gt_obj is not None else None
            yield f"{section}.{fname}", fmetric, ov, gv

    @staticmethod
    def _list_leaves(
        section: str,
        spec: dict[str, MetricName],
        out_list: list[Any],
        gt_list: list[Any],
    ) -> Iterable[tuple[str, MetricName, Any, Any]]:
        key_fields = LIST_ALIGNMENT_KEYS.get(section)
        if not key_fields:
            # Fall back to the first non-ignored declared field as the key.
            key_fields = (
                (next((k for k, v in spec.items() if v != "ignore"), next(iter(spec))),)
                if spec
                else ()
            )

        matched, unmatched_gt, unmatched_out = _align_rows(out_list, gt_list, key_fields)

        for i, (out_row, gt_row) in enumerate(matched):
            for fname, fmetric in spec.items():
                if fmetric == "ignore":
                    continue
                yield (
                    f"{section}[{i}].{fname}",
                    fmetric,
                    getattr(out_row, fname, None),
                    getattr(gt_row, fname, None),
                )

        # Unmatched GT rows: only score the fields the GT actually populated.
        # Empty / None GT cells are skipped so a sparsely-filled missed row
        # contributes one zero per real fact (instead of one zero plus several
        # trivial empty-vs-empty 1.0s).
        for j, gt_row in enumerate(unmatched_gt):
            for fname, fmetric in spec.items():
                if fmetric == "ignore":
                    continue
                gv = getattr(gt_row, fname, None)
                if _normalize(gv) == "":
                    continue
                yield (
                    f"{section}[missed_{j}].{fname}",
                    fmetric,
                    None,
                    gv,
                )

        # Unmatched output rows: symmetric — only score the fields the parser
        # actually populated. Empty cells in a hallucinated row don't count
        # as either right or wrong; they're skipped entirely.
        for j, out_row in enumerate(unmatched_out):
            for fname, fmetric in spec.items():
                if fmetric == "ignore":
                    continue
                ov = getattr(out_row, fname, None)
                if _normalize(ov) == "":
                    continue
                yield (
                    f"{section}[extra_{j}].{fname}",
                    fmetric,
                    ov,
                    None,
                )

    async def _run_llm_judge(
        self,
        *,
        output_cif: CompleteCIFOutput,
        gt_cif: CompleteCIFOutput,
        transcript: Transcript,
        section_averages: dict[str, float],
    ) -> list[LlmJudgeReportedIssue]:
        """
        Collect the ``(section, output_payload, gt_payload)`` triples for
        sections whose field-score average is below 1.0 and dispatch them
        to the LLM judge.
        """
        assert self._llm_judge is not None

        sections_to_judge: list[tuple[str, Any, Any]] = []
        for section, avg in section_averages.items():
            if avg >= 1.0:
                continue
            out_payload = _section_payload(output_cif, section)
            gt_payload = _section_payload(gt_cif, section)
            sections_to_judge.append((section, out_payload, gt_payload))

        if not sections_to_judge:
            return []

        return await self._llm_judge.judge_sections(
            sections=sections_to_judge,
            transcript=transcript,
        )

    @staticmethod
    def _embedding_score(
        out_val: Any,
        gt_val: Any,
        embeddings: dict[str, list[float]],
    ) -> float:
        ov = _normalize(out_val)
        gv = _normalize(gt_val)
        if not ov and not gv:
            return 1.0
        if not ov or not gv:
            return 0.0
        if ov == gv:
            return 1.0
        return _cosine(embeddings[ov], embeddings[gv])

    @staticmethod
    def _aggregate(field_scores: list[FieldScore]) -> EvaluationResult:
        def _avg(scores: list[float]) -> float:
            return sum(scores) / len(scores) if scores else 0.0

        all_scores = [s.score for s in field_scores]
        em_scores = [s.score for s in field_scores if s.metric == "exact_match"]
        emb_scores = [s.score for s in field_scores if s.metric == "embedding"]

        section_buckets: dict[str, list[float]] = {}
        for fs in field_scores:
            section_buckets.setdefault(_section_label(fs.path), []).append(fs.score)

        return EvaluationResult(
            field_scores=field_scores,
            overall=_avg(all_scores),
            exact_match_avg=_avg(em_scores),
            embedding_avg=_avg(emb_scores),
            section_averages={k: _avg(v) for k, v in section_buckets.items()},
        )


__all__ = ["Evaluator", "EvaluationResult", "FieldScore"]
