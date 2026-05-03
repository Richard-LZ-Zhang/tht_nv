#!/usr/bin/env python3
"""
Run a CIF parser on a synthetic dataset and evaluate against ground truth.

Discovers every ``sample_*`` folder under ``--input-dir`` (recursively, so
both flat and per-model layouts produced by
``scripts/generate_synthetic_data.py`` work), runs ``parser.vanilla.VanillaParser``
on each transcript, then scores each prediction against the sample's
``cif.json`` using the embedding-aware ``Evaluator`` from ``evaluation/``.

Per-sample artifacts and an overall summary are written to a fresh
``<run-name>__<timestamp>`` directory under ``DATA_DIR/benchmark_outputs/``::

    data/benchmark_outputs/
        run_name__2026-05-02T11-50-12/
            run_meta.json                  # quick header + aggregates
            summary.json                   # full BenchmarkRunSummary (per-sample rollups)
            samples/
                sample_000_gpt-5-mini/
                    meta.json              # path back to the input sample dir
                    predicted_cif.json
                    eval.json              # full per-field EvaluationResult

Inputs are referenced by **path**; we never copy CIF/transcript JSON into
the benchmark output, so the run dir stays a thin overlay on the dataset.

Usage::

    uv run python scripts/run_benchmark.py \\
        --input-dir data/synthetic_data/2026-05-02T11-28-50

    uv run python scripts/run_benchmark.py \\
        --input-dir data/synthetic_data/2026-05-02T11-28-50 \\
        --run-name vanilla_4o_mini \\
        --model gpt-4o-mini --reasoning-effort medium --limit 4
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from constants import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation import Evaluator, LlmJudge  # noqa: E402
from parser.vanilla import VanillaParser  # noqa: E402
from utils.benchmark import BENCHMARK_OUTPUTS_DIR, run_benchmark, run_timestamp  # noqa: E402
from utils.llm_client import ResponsesLLMClient  # noqa: E402

_REASONING_CHOICES = ("none", "minimal", "low", "medium", "high", "xhigh")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Synthetic dataset root (e.g. data/synthetic_data/<timestamp>/). "
        "Searched recursively for sample_* folders.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=BENCHMARK_OUTPUTS_DIR,
        help=f"Parent directory for benchmark runs (default: {BENCHMARK_OUTPUTS_DIR}).",
    )
    p.add_argument(
        "--model",
        default="gpt-5.4-mini",
        help="OpenAI model used by VanillaParser (default: gpt-4o-mini).",
    )
    p.add_argument(
        "--reasoning-effort",
        choices=_REASONING_CHOICES,
        default=None,
        help="Optional reasoning effort (only meaningful for reasoning models).",
    )
    p.add_argument(
        "--embedding-model",
        default="text-embedding-3-large",
        help="OpenAI embedding model used for embedding metric (default: text-embedding-3-small).",
    )
    p.add_argument(
        "--max-concurrency",
        type=int,
        default=20,
        help="Max in-flight LLM calls across parser + evaluator (default: 8).",
    )
    p.add_argument(
        "--eval-concurrency",
        type=int,
        default=20,
        help="Max in-flight per-sample evaluations (default: 4).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of samples to evaluate (debug aid).",
    )
    p.add_argument(
        "--run-name",
        default="run_name",
        help="Short label prepended to the timestamp in the run-folder name "
        "(default: 'run_name'). Final folder is "
        "``<output-dir>/<run-name>__<timestamp>/``. Ignored when --run-id is set.",
    )
    p.add_argument(
        "--run-id",
        default=None,
        help="Fully override the run-folder name (default: "
        "<run-name>__<timestamp>). When set, --run-name is ignored.",
    )
    p.add_argument(
        "--no-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Bypass the on-disk LLM response cache for parser calls (default: cache enabled).",
    )
    p.add_argument(
        "--judge-model",
        default="gpt-5.4-mini",
        help="Model used by the per-section LLM judge. Pass an empty string "
        "to disable the judge entirely (default: gpt-5.4-mini).",
    )
    p.add_argument(
        "--judge-reasoning-effort",
        choices=_REASONING_CHOICES,
        default="low",
        help="Reasoning effort for the judge model (only meaningful for "
        "reasoning models; default: low).",
    )
    return p.parse_args()


async def _amain(args: argparse.Namespace) -> None:
    llm = ResponsesLLMClient(max_concurrency=max(4, args.max_concurrency))

    parser = VanillaParser(
        model_name=args.model,
        reasoning_effort=args.reasoning_effort,
        llm=llm,
        use_cache=not args.no_cache,
    )

    judge_model = args.judge_model.strip() or None
    llm_judge = LlmJudge(
        model_name=judge_model,
        llm=llm,
        reasoning_effort=args.judge_reasoning_effort,
        use_cache=not args.no_cache,
        max_concurrency=1, # Set at 1 because the evaluator is run using asyncio gather with eval_concurrency
    )
    evaluator = Evaluator(
        embedding_model=args.embedding_model,
        llm=llm,
        llm_judge=llm_judge,
    )

    parser_kwargs = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "use_cache": not args.no_cache,
        "judge_model": judge_model,
        "judge_reasoning_effort": args.judge_reasoning_effort if judge_model else None,
    }

    run_id = args.run_id or f"{args.run_name}__{run_timestamp()}"

    summary = await run_benchmark(
        parser=parser,
        evaluator=evaluator,
        dataset_dir=args.input_dir,
        output_root=args.output_dir,
        parser_name="vanilla",
        parser_kwargs=parser_kwargs,
        run_id=run_id,
        limit=args.limit,
        eval_concurrency=args.eval_concurrency,
    )

    judge_line = (
        f"\n  llm_judge    = model={summary.llm_judge_model} "
        f"total_mistakes={summary.llm_judge_mistakes_total} "
        f"avg_per_sample={summary.llm_judge_mistakes_avg:.2f}"
        if summary.llm_judge_model
        else ""
    )
    print(
        f"\nSummary ({summary.num_samples} samples)"
        f"\n  overall      = {summary.overall:.3f}"
        f"\n  exact_match  = {summary.exact_match_avg:.3f}"
        f"\n  embedding    = {summary.embedding_avg:.3f}"
        + judge_line
        + f"\n  output_dir   = {summary.output_dir}",
    )


def main() -> None:
    asyncio.run(_amain(_parse_args()))


if __name__ == "__main__":
    main()
