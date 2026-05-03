#!/usr/bin/env python3
"""
Generate synthetic advisor-client fact-find samples.

Each run creates a fresh timestamped subdirectory. ``--num-samples-per-model``
samples are generated for every model listed in ``--models``, giving a total
of ``len(models) * num_samples_per_model`` samples. Models are processed
**sequentially** so the ``--max-concurrency`` cap applies to each batch
faithfully.

Output is flat — no per-model subdirectory. When more than one model is
supplied, sample ids (and therefore folder names) are suffixed with the
sanitized model name to avoid collisions. The model used to generate each
sample is recorded in ``meta.json``::

    data/synthetic_data/
        2026-05-02T10-41-30/
            sample_000_gpt-5-mini/
                cif.json
                cif_initial.json
                narrative.txt
                transcript.json
                meta.json         # includes "model": "gpt-5-mini"
            sample_000_gpt-4o-mini/
                ...
            sample_001_gpt-5-mini/
                ...

For single-model runs the suffix is omitted and folders are just
``sample_000/``, ``sample_001/`` etc.

The per-sample seed is ``f"{seed_prefix}:{index}"`` — the same index uses
the same scenario + style reference across models, giving an apples-to-apples
comparison.

Usage::

    uv run python scripts/generate_synthetic_data.py -n 5
    uv run python scripts/generate_synthetic_data.py \\
        -n 10 --models gpt-5.4-mini gpt-4.1 --seed-prefix run-2026-05-02
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime
from pathlib import Path

from constants import DATA_DIR, REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synthetic_data import SyntheticDataGenerator, write_sample  # noqa: E402
from utils.llm_client import ResponsesLLMClient  # noqa: E402

DEFAULT_OUT_DIR = DATA_DIR / "synthetic_data"


def _run_timestamp() -> str:
    """Filesystem-safe local timestamp, e.g. ``2026-05-02T10-41-30``."""
    return datetime.now().strftime("%Y-%m-%dT%H-%M-%S")


def _sanitize_model_name(name: str) -> str:
    """Make ``name`` safe as a single path segment (replace slashes/whitespace)."""
    return name.replace("/", "_").replace(":", "_").replace(" ", "_")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "-n",
        "--num-samples-per-model",
        type=int,
        default=3,
        help="Number of samples to generate PER MODEL (default: 3). "
        "Total samples = len(--models) * this value.",
    )
    p.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="First sample index (for appending to an existing run).",
    )
    p.add_argument(
        "--seed-prefix",
        default="default",
        help="String mixed into every sample seed so different runs produce "
        "different style references even with the same indices.",
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=["gpt-5.4-mini"],
        help="One or more OpenAI model names. Each produces its own "
        "sample_NNN subtree under <out-dir>/<timestamp>/<model>/ "
        "(default: gpt-5.4-mini).",
    )
    p.add_argument(
        "--max-concurrency",
        type=int,
        default=4,
        help="Max parallel samples within a single model's batch (default: 20).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=(
            f"Parent output directory (default: {DEFAULT_OUT_DIR}). "
            "A timestamped subdirectory is created inside it for each run. "
            "Sample folders sit directly under that timestamped directory "
            "(no per-model folder); the model name is stored in meta.json."
        ),
    )
    p.add_argument(
        "--no-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bypass the on-disk LLM response cache. (default: True)",
    )
    p.add_argument(
        "--style-snippet-turns",
        type=int,
        default=35,
        help="How many turns of the GT transcript to include as style example.",
    )
    return p.parse_args()


async def _amain(args: argparse.Namespace) -> None:
    run_dir: Path = args.out_dir / _run_timestamp()
    run_dir.mkdir(parents=True, exist_ok=True)

    # Shared LLM client across models so all calls share one cache. The
    # per-batch concurrency cap (``args.max_concurrency``) is enforced inside
    # ``generate_batch``; we just give the HTTP client enough headroom.
    llm = ResponsesLLMClient(max_concurrency=max(4, args.max_concurrency * 2))

    multi_model = len(args.models) > 1
    total = len(args.models) * args.num_samples_per_model
    print(
        f"Generating {total} samples "
        f"({args.num_samples_per_model} per model × {len(args.models)} models, sequential) "
        f"seed_prefix={args.seed_prefix!r} → {run_dir}",
    )

    # Iterate models **sequentially** so ``--max-concurrency`` is the true
    # upper bound on in-flight samples at any moment.
    for model in args.models:
        model_tag = _sanitize_model_name(model)
        suffix = f"_{model_tag}" if multi_model else ""

        specs: list[tuple[str, str]] = [
            (
                f"sample_{args.start_index + i:03d}{suffix}",
                f"{args.seed_prefix}:{args.start_index + i}",
            )
            for i in range(args.num_samples_per_model)
        ]

        gen = SyntheticDataGenerator(
            model_name=model,
            llm=llm,
            use_cache=not args.no_cache,
            style_snippet_turns=args.style_snippet_turns,
        )
        samples = await gen.generate_batch(
            specs,
            max_concurrency=args.max_concurrency,
            tqdm_desc=f"samples[{model}]",
        )

        for sample in samples:
            sdir = run_dir / sample.sample_id
            write_sample(sample, sdir)
            n_turns = len(sample.transcript.transcript_turns)
            print(
                f"  [{model}] wrote {sdir.relative_to(REPO_ROOT)}  "
                f"(turns={n_turns}, speakers={sample.transcript.speakers}, "
                f"style={sample.style_example_source})",
            )

    print(f"Done. {total} samples under {run_dir}.")


def main() -> None:
    asyncio.run(_amain(_parse_args()))


if __name__ == "__main__":
    main()
