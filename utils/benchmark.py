"""
Run a CIF parser on a synthetic dataset directory and evaluate against ground truth.

A *synthetic dataset directory* is anything produced by
``scripts/generate_synthetic_data.py`` — i.e. a tree (flat or grouped per
model) of ``sample_*`` folders, each containing ``cif.json``,
``transcript.json``, ``narrative.txt`` and ``meta.json``. We discover them
with :func:`discover_sample_dirs`, which walks the tree looking for
``meta.json`` files alongside the other expected artifacts.

Outputs live under ``DATA_DIR / "benchmark_outputs" / <run_id>/`` with the
following structure::

    <run_id>/
        run_meta.json                     # quick header (input dataset, parser, aggregates)
        summary.json                      # full BenchmarkRunSummary (incl. per-sample rollups)
        samples/
            <sample_id>/
                meta.json                 # pointer to the input sample dir + artifact paths
                predicted_cif.json        # parser output (CompleteCIFOutput)
                eval.json                 # full EvaluationResult (per-field scores + aggregates)

Per-sample files reference the *input* CIF / transcript by path (relative to
``REPO_ROOT`` when possible) rather than copying them, so the benchmark
output stays a thin overlay on top of the dataset.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from tqdm.asyncio import tqdm as tqdm_async

from constants import DATA_DIR, REPO_ROOT
from evaluation import EvaluationResult, Evaluator
from models.data_output_format import CompleteCIFOutput
from parser.base import BaseCIFParser
from synthetic_data import SyntheticSample, load_sample

BENCHMARK_OUTPUTS_DIR: Path = DATA_DIR / "benchmark_outputs"

_REQUIRED_SAMPLE_FILES: tuple[str, ...] = ("cif.json", "transcript.json", "meta.json")


def run_timestamp() -> str:
    """Filesystem-safe local timestamp, e.g. ``2026-05-02T11-50-12``."""
    return datetime.now().strftime("%Y-%m-%dT%H-%M-%S")


def discover_sample_dirs(dataset_dir: Path) -> list[Path]:
    """
    Return every subdirectory of ``dataset_dir`` that looks like a synthetic sample.

    Walks recursively so both layouts produced by
    ``generate_synthetic_data.py`` are supported (flat
    ``<run>/sample_NNN/`` and the older grouped
    ``<run>/<model>/sample_NNN/``).
    """
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")
    found: list[Path] = []
    for meta_path in sorted(dataset_dir.rglob("meta.json")):
        sd = meta_path.parent
        if all((sd / f).is_file() for f in _REQUIRED_SAMPLE_FILES):
            found.append(sd)
    return found


def _try_repo_relative(path: Path) -> str:
    """Return ``path`` relative to ``REPO_ROOT`` when possible, else absolute."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(resolved)


def _atomic_write_text(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def _write_json(path: Path, payload: str) -> None:
    _atomic_write_text(path, payload + ("\n" if not payload.endswith("\n") else ""))


# --- Result models ------------------------------------------------------------


class SampleBenchmarkResult(BaseModel):
    """Per-sample roll-up persisted into the run summary."""

    sample_id: str
    input_sample_dir: str = Field(
        ...,
        description="Path to the input synthetic sample directory "
        "(relative to REPO_ROOT when possible).",
    )
    generator_model: str = Field(
        default="",
        description="Name of the model that generated the synthetic sample.",
    )
    overall: float
    exact_match_avg: float
    embedding_avg: float
    section_averages: dict[str, float] = Field(default_factory=dict)
    llm_judge_reported_mistakes: int = Field(
        default=0,
        description="Count of issues flagged by the LLM judge for this sample "
        "(0 when the judge is disabled).",
    )


class BenchmarkRunSummary(BaseModel):
    """Aggregate metrics + per-sample rollups for one parser run."""

    run_id: str
    timestamp: str
    parser_name: str
    parser_kwargs: dict[str, Any] = Field(default_factory=dict)
    embedding_model: str
    llm_judge_model: str | None = Field(
        default=None,
        description="Model used by the LLM judge, or ``None`` when disabled.",
    )
    input_dataset_dir: str = Field(
        ...,
        description="Path to the synthetic dataset root that was evaluated "
        "(relative to REPO_ROOT when possible).",
    )
    output_dir: str
    num_samples: int
    overall: float
    exact_match_avg: float
    embedding_avg: float
    llm_judge_mistakes_total: int = Field(
        default=0,
        description="Sum of ``llm_judge_reported_mistakes`` across all samples.",
    )
    llm_judge_mistakes_avg: float = Field(
        default=0.0,
        description="Mean of ``llm_judge_reported_mistakes`` across all samples.",
    )
    section_averages: dict[str, float] = Field(default_factory=dict)
    samples: list[SampleBenchmarkResult] = Field(default_factory=list)


# --- Public entry point -------------------------------------------------------


async def run_benchmark(
    *,
    parser: BaseCIFParser,
    evaluator: Evaluator,
    dataset_dir: Path,
    output_root: Path | None = None,
    parser_name: str,
    parser_kwargs: dict[str, Any] | None = None,
    run_id: str | None = None,
    limit: int | None = None,
    eval_concurrency: int = 4,
) -> BenchmarkRunSummary:
    """
    Parse every synthetic sample under ``dataset_dir`` with ``parser`` and
    evaluate each prediction against the sample's ground-truth CIF.

    Args:
        parser: any ``BaseCIFParser`` implementation.
        evaluator: configured ``Evaluator`` (controls embedding model + cache).
        dataset_dir: synthetic dataset root (a single timestamped run directory).
        output_root: parent for the new run dir (default ``DATA_DIR/benchmark_outputs``).
        parser_name: short label stored in ``run_meta.json`` and ``summary.json``.
        parser_kwargs: extra metadata describing the parser config (e.g. model name).
        run_id: override for the new run-folder name (default: timestamp).
        limit: optional cap on number of samples to process.
        eval_concurrency: max in-flight ``evaluator.evaluate(...)`` calls.

    Returns the persisted :class:`BenchmarkRunSummary`.
    """
    sample_dirs = discover_sample_dirs(dataset_dir)
    if not sample_dirs:
        raise FileNotFoundError(
            f"No synthetic samples found under {dataset_dir}. "
            "Expected sample folders containing cif.json / transcript.json / meta.json.",
        )
    if limit is not None:
        sample_dirs = sample_dirs[:limit]

    samples: list[SyntheticSample] = [load_sample(sd) for sd in sample_dirs]

    output_root = output_root or BENCHMARK_OUTPUTS_DIR
    rid = run_id or run_timestamp()
    run_dir = output_root / rid
    samples_dir = run_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Benchmarking {len(samples)} samples from {dataset_dir} "
        f"with parser={parser_name} → {run_dir}",
    )

    # 1) Parse all transcripts (parser controls its own concurrency / batching).
    predictions: list[CompleteCIFOutput] = await parser.batch_parse_transcript(
        [s.transcript for s in samples],
    )
    if len(predictions) != len(samples):
        raise RuntimeError(
            f"Parser returned {len(predictions)} predictions for {len(samples)} samples.",
        )

    # 2) Evaluate each prediction vs ground-truth CIF (bounded concurrency).
    # The transcript is passed through so the optional LLM judge inside the
    # evaluator can re-review any section that didn't score a clean 1.0.
    eval_sem = asyncio.Semaphore(max(1, eval_concurrency))

    async def _eval_one(pred: CompleteCIFOutput, sample: SyntheticSample) -> EvaluationResult:
        async with eval_sem:
            return await evaluator.evaluate(
                pred,
                sample.cif,
                transcript=sample.transcript,
            )

    eval_tasks = [_eval_one(p, s) for p, s in zip(predictions, samples, strict=True)]
    eval_results: list[EvaluationResult] = await tqdm_async.gather(
        *eval_tasks,
        total=len(eval_tasks),
        desc="evaluate",
    )

    # 3) Persist per-sample artifacts and collect roll-ups.
    sample_rollups: list[SampleBenchmarkResult] = []
    for sample_dir, sample, prediction, evaluation in zip(
        sample_dirs, samples, predictions, eval_results, strict=True,
    ):
        sample_out_dir = samples_dir / sample.sample_id
        sample_out_dir.mkdir(parents=True, exist_ok=True)

        input_rel = _try_repo_relative(sample_dir)
        sample_meta = {
            "sample_id": sample.sample_id,
            "generator_model": sample.model,
            "generator_seed": sample.seed,
            "scenario": sample.scenario,
            "style_example_source": sample.style_example_source,
            "input_sample_dir": input_rel,
            "input_files": {
                "cif": f"{input_rel}/cif.json",
                "transcript": f"{input_rel}/transcript.json",
                "narrative": f"{input_rel}/narrative.txt",
                "meta": f"{input_rel}/meta.json",
            },
        }
        import json

        _write_json(sample_out_dir / "meta.json", json.dumps(sample_meta, indent=2, ensure_ascii=False))
        _write_json(
            sample_out_dir / "predicted_cif.json",
            prediction.model_dump_json(indent=2, by_alias=True),
        )
        _write_json(
            sample_out_dir / "eval.json",
            evaluation.model_dump_json(indent=2),
        )

        sample_rollups.append(
            SampleBenchmarkResult(
                sample_id=sample.sample_id,
                input_sample_dir=input_rel,
                generator_model=sample.model,
                overall=evaluation.overall,
                exact_match_avg=evaluation.exact_match_avg,
                embedding_avg=evaluation.embedding_avg,
                section_averages=dict(evaluation.section_averages),
                llm_judge_reported_mistakes=evaluation.llm_judge_reported_mistakes,
            ),
        )

    # 4) Aggregate across samples (mean of per-sample means; samples are equal-weighted).
    def _avg(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    overall = _avg([s.overall for s in sample_rollups])
    em_avg = _avg([s.exact_match_avg for s in sample_rollups])
    emb_avg = _avg([s.embedding_avg for s in sample_rollups])

    section_avgs: dict[str, list[float]] = {}
    for s in sample_rollups:
        for sec, val in s.section_averages.items():
            section_avgs.setdefault(sec, []).append(val)
    section_averages = {sec: _avg(vals) for sec, vals in section_avgs.items()}

    judge_counts = [s.llm_judge_reported_mistakes for s in sample_rollups]
    judge_model = (
        evaluator.llm_judge.model_name
        if evaluator.llm_judge is not None and evaluator.llm_judge.enabled
        else None
    )

    summary = BenchmarkRunSummary(
        run_id=rid,
        timestamp=rid,
        parser_name=parser_name,
        parser_kwargs=parser_kwargs or {},
        embedding_model=evaluator.embedding_model,
        llm_judge_model=judge_model,
        input_dataset_dir=_try_repo_relative(dataset_dir),
        output_dir=_try_repo_relative(run_dir),
        num_samples=len(sample_rollups),
        overall=overall,
        exact_match_avg=em_avg,
        embedding_avg=emb_avg,
        llm_judge_mistakes_total=sum(judge_counts),
        llm_judge_mistakes_avg=_avg([float(x) for x in judge_counts]),
        section_averages=section_averages,
        samples=sample_rollups,
    )

    _write_json(run_dir / "summary.json", summary.model_dump_json(indent=2))

    # `run_meta.json` is a slim header for quick inspection — same data minus
    # the per-sample rollups (which can be large with many samples).
    run_meta = summary.model_dump()
    run_meta.pop("samples", None)
    import json

    _write_json(run_dir / "run_meta.json", json.dumps(run_meta, indent=2, ensure_ascii=False))

    judge_note = (
        f" judge_mistakes={sum(judge_counts)} (avg={_avg([float(x) for x in judge_counts]):.2f})"
        if judge_model is not None
        else ""
    )
    print(
        f"Done. {len(sample_rollups)} samples evaluated. "
        f"overall={overall:.3f} exact={em_avg:.3f} embed={emb_avg:.3f}"
        + judge_note,
    )
    return summary


__all__ = [
    "BENCHMARK_OUTPUTS_DIR",
    "BenchmarkRunSummary",
    "SampleBenchmarkResult",
    "discover_sample_dirs",
    "run_benchmark",
    "run_timestamp",
]
