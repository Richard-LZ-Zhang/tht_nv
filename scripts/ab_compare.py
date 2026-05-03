#!/usr/bin/env python3
"""
A/B-compare two benchmark runs produced by ``scripts/run_benchmark.py``.

For every per-sample ``eval.json`` under the two run directories we pull
four scalar metrics:

- ``overall``                     (higher = better)
- ``exact_match_avg``             (higher = better)
- ``embedding_avg``               (higher = better)
- ``llm_judge_reported_mistakes`` (lower  = better)

Samples are paired by ``sample_id`` so runs that evaluated the same
synthetic dataset can be compared with a paired test (paired t-test +
Wilcoxon signed-rank as a non-parametric fallback, plus Cohen's d for
effect size). Samples present on only one side are noted but excluded
from the tests. When there is no intersection we fall back to
independent-samples tests (Welch's t, Mann-Whitney U).

For each metric we print mean, std, 2σ bands, and the paired delta
(B - A), then render one subplot per metric with two boxes (A, B):

- the standard box-and-whiskers (median / IQR / 1.5·IQR whiskers),
- a red diamond marking the mean,
- a horizontal error bar showing the requested mean ± 2σ band.

Usage::

    uv run python scripts/ab_compare.py \\
        data/benchmark_outputs/<run_A> \\
        data/benchmark_outputs/<run_B> \\
        [--output ab_compare.png] [--show]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats  # type: ignore[import-untyped]

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Metric id -> (display label, "higher_is_better")
_METRICS: list[tuple[str, str, bool]] = [
    ("overall", "Overall", True),
    ("exact_match_avg", "Exact match", True),
    ("embedding_avg", "Embedding", True),
    ("llm_judge_reported_mistakes", "Judge mistakes", False),
]


# --- Loading -----------------------------------------------------------------


@dataclass
class RunData:
    run_id: str
    path: Path
    # sample_id -> metric_id -> value
    samples: dict[str, dict[str, float]]

    def metric_vector(self, sample_ids: list[str], metric: str) -> np.ndarray:
        return np.array([self.samples[sid][metric] for sid in sample_ids], dtype=float)


def _load_run(run_dir: Path) -> RunData:
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    samples_root = run_dir / "samples"
    if not samples_root.is_dir():
        raise FileNotFoundError(f"No 'samples/' folder under {run_dir}.")

    samples: dict[str, dict[str, float]] = {}
    for sample_dir in sorted(samples_root.iterdir()):
        if not sample_dir.is_dir():
            continue
        eval_path = sample_dir / "eval.json"
        if not eval_path.is_file():
            continue
        payload = json.loads(eval_path.read_text(encoding="utf-8"))
        samples[sample_dir.name] = {
            key: float(payload.get(key, 0.0) or 0.0) for key, _, _ in _METRICS
        }

    if not samples:
        raise RuntimeError(f"No parseable samples under {samples_root}.")
    return RunData(run_id=run_dir.name, path=run_dir, samples=samples)


# --- Stats helpers -----------------------------------------------------------


def _cohens_d_paired(diff: np.ndarray) -> float:
    """Paired Cohen's d: mean(diff) / std(diff, ddof=1). Returns 0.0 if std==0."""
    if diff.size < 2:
        return 0.0
    sd = float(np.std(diff, ddof=1))
    return float(np.mean(diff) / sd) if sd > 0.0 else 0.0


def _cohens_d_unpaired(a: np.ndarray, b: np.ndarray) -> float:
    """Unpaired Cohen's d with pooled SD."""
    if a.size < 2 or b.size < 2:
        return 0.0
    sa, sb = float(np.std(a, ddof=1)), float(np.std(b, ddof=1))
    na, nb = a.size, b.size
    pooled = np.sqrt(((na - 1) * sa**2 + (nb - 1) * sb**2) / (na + nb - 2))
    return float((np.mean(b) - np.mean(a)) / pooled) if pooled > 0.0 else 0.0


@dataclass
class MetricStats:
    metric: str
    label: str
    higher_is_better: bool
    a: np.ndarray
    b: np.ndarray
    paired: bool
    paired_t_p: float | None
    wilcoxon_p: float | None
    welch_t_p: float | None
    mannwhitney_p: float | None
    cohens_d: float

    @property
    def mean_a(self) -> float:
        return float(np.mean(self.a)) if self.a.size else 0.0

    @property
    def mean_b(self) -> float:
        return float(np.mean(self.b)) if self.b.size else 0.0

    @property
    def std_a(self) -> float:
        return float(np.std(self.a, ddof=1)) if self.a.size > 1 else 0.0

    @property
    def std_b(self) -> float:
        return float(np.std(self.b, ddof=1)) if self.b.size > 1 else 0.0

    @property
    def delta(self) -> float:
        return self.mean_b - self.mean_a

    @property
    def direction(self) -> str:
        """Human-readable summary: which run wins under higher/lower-is-better."""
        if self.delta == 0.0:
            return "tie"
        b_bigger = self.delta > 0
        b_wins = b_bigger if self.higher_is_better else not b_bigger
        return "B wins" if b_wins else "A wins"

    def best_p(self) -> float | None:
        """The most relevant p-value (paired if available, else unpaired)."""
        if self.paired:
            return self.paired_t_p
        return self.welch_t_p


def _compute_metric_stats(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    metric: str,
    label: str,
    higher_is_better: bool,
    paired: bool,
) -> MetricStats:
    paired_t_p: float | None = None
    wilcoxon_p: float | None = None
    welch_t_p: float | None = None
    mannwhitney_p: float | None = None
    cohens_d = 0.0

    if paired and a_vals.size > 1:
        diff = b_vals - a_vals
        # Paired t-test: skip when diffs are all exactly zero (scipy warns + returns NaN).
        if np.any(diff != 0):
            t_res = stats.ttest_rel(b_vals, a_vals)
            paired_t_p = float(t_res.pvalue)
            try:
                w_res = stats.wilcoxon(b_vals, a_vals, zero_method="wilcox")
                wilcoxon_p = float(w_res.pvalue)
            except ValueError:
                wilcoxon_p = None
        cohens_d = _cohens_d_paired(diff)
    elif not paired and a_vals.size > 1 and b_vals.size > 1:
        t_res = stats.ttest_ind(b_vals, a_vals, equal_var=False)
        welch_t_p = float(t_res.pvalue)
        mw_res = stats.mannwhitneyu(b_vals, a_vals, alternative="two-sided")
        mannwhitney_p = float(mw_res.pvalue)
        cohens_d = _cohens_d_unpaired(a_vals, b_vals)

    return MetricStats(
        metric=metric,
        label=label,
        higher_is_better=higher_is_better,
        a=a_vals,
        b=b_vals,
        paired=paired,
        paired_t_p=paired_t_p,
        wilcoxon_p=wilcoxon_p,
        welch_t_p=welch_t_p,
        mannwhitney_p=mannwhitney_p,
        cohens_d=cohens_d,
    )


# --- Pretty printing ---------------------------------------------------------


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "      —"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_v(v: float) -> str:
    return f"{v:.4f}"


def _print_header(run_a: RunData, run_b: RunData, common: list[str], paired: bool) -> None:
    print()
    print(f"Run A : {run_a.run_id}  (n={len(run_a.samples)})")
    print(f"Run B : {run_b.run_id}  (n={len(run_b.samples)})")
    only_a = sorted(set(run_a.samples) - set(run_b.samples))
    only_b = sorted(set(run_b.samples) - set(run_a.samples))
    if only_a:
        print(f"  only in A: {len(only_a)}  (first 5: {only_a[:5]})")
    if only_b:
        print(f"  only in B: {len(only_b)}  (first 5: {only_b[:5]})")
    print(f"Paired samples used for tests: {len(common)}  (paired={paired})")
    print()


def _print_metric_table(all_stats: list[MetricStats]) -> None:
    headers = (
        f"{'Metric':<15} {'mean A':>10} {'std A':>9} {'mean B':>10} {'std B':>9} "
        f"{'Δ (B-A)':>10} {'d':>7} {'paired t':>10} {'Wilcoxon':>10} "
        f"{'Welch t':>10} {'MWU':>10} {'winner':>8}"
    )
    print(headers)
    print("-" * len(headers))
    for s in all_stats:
        print(
            f"{s.label:<15} {_fmt_v(s.mean_a):>10} {_fmt_v(s.std_a):>9} "
            f"{_fmt_v(s.mean_b):>10} {_fmt_v(s.std_b):>9} {s.delta:>+10.4f} "
            f"{s.cohens_d:>+7.2f} {_fmt_p(s.paired_t_p):>10} "
            f"{_fmt_p(s.wilcoxon_p):>10} {_fmt_p(s.welch_t_p):>10} "
            f"{_fmt_p(s.mannwhitney_p):>10} {s.direction:>8}"
        )
    print()
    print(
        "Note: higher-is-better for 'Overall', 'Exact match', 'Embedding'; "
        "lower-is-better for 'Judge mistakes'. ",
    )
    print("'winner' accounts for that direction.")
    print()


def _print_2sigma_bands(all_stats: list[MetricStats]) -> None:
    print("2σ bands (mean ± 2·std):")
    for s in all_stats:
        a_lo, a_hi = s.mean_a - 2 * s.std_a, s.mean_a + 2 * s.std_a
        b_lo, b_hi = s.mean_b - 2 * s.std_b, s.mean_b + 2 * s.std_b
        print(
            f"  {s.label:<15}  A: [{a_lo:+.4f}, {a_hi:+.4f}]    "
            f"B: [{b_lo:+.4f}, {b_hi:+.4f}]",
        )
    print()


# --- Plotting ----------------------------------------------------------------


def _short_label(run_id: str, max_len: int = 28) -> str:
    """Trim trailing ``__<timestamp>`` suffix if present, then cap length."""
    head = run_id.split("__", 1)[0] or run_id
    return head if len(head) <= max_len else head[: max_len - 1] + "…"


def _plot_boxplots(
    all_stats: list[MetricStats],
    label_a: str,
    label_b: str,
    output_path: Path,
    show: bool,
) -> None:
    n = len(all_stats)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 5.2), squeeze=False)
    axes_flat = axes.flatten()

    positions = [1, 2]
    box_color_a = "#4c78a8"
    box_color_b = "#f58518"
    mean_color = "#d62728"

    for ax, s in zip(axes_flat, all_stats, strict=True):
        data = [s.a, s.b]
        bp = ax.boxplot(
            data,
            positions=positions,
            widths=0.55,
            patch_artist=True,
            showmeans=False,
            medianprops=dict(color="black", linewidth=1.4),
            flierprops=dict(marker="o", markersize=3, markerfacecolor="#888", alpha=0.6),
        )
        for patch, color in zip(bp["boxes"], (box_color_a, box_color_b), strict=True):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)

        means = [s.mean_a, s.mean_b]
        stds = [s.std_a, s.std_b]
        ax.errorbar(
            positions,
            means,
            yerr=[2 * v for v in stds],
            fmt="D",
            color=mean_color,
            ecolor=mean_color,
            elinewidth=1.8,
            capsize=7,
            capthick=1.6,
            markersize=7,
            label="mean ± 2σ",
            zorder=5,
        )

        ax.set_xticks(positions)
        ax.set_xticklabels([label_a, label_b])
        ax.tick_params(axis="x", rotation=12)
        title_p = _fmt_p(s.best_p()) if s.best_p() is not None else "—"
        arrow = "↑" if s.higher_is_better else "↓"
        ax.set_title(
            f"{s.label} {arrow}\nΔ={s.delta:+.4f}  d={s.cohens_d:+.2f}  p={title_p}",
            fontsize=11,
        )
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

        ax.legend(loc="best", fontsize=8, framealpha=0.9)

    fig.suptitle(f"A/B comparison: {label_a}  vs.  {label_b}", fontsize=12, y=1.02)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved box plot → {output_path}")
    if show:
        plt.show()
    plt.close(fig)


# --- CLI / entrypoint --------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("run_a", type=Path, help="Path to the first benchmark run directory.")
    p.add_argument("run_b", type=Path, help="Path to the second benchmark run directory.")
    p.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="PNG output path for the box plot. Defaults to "
        "``<run_a>/ab_vs_<run_b_basename>.png``.",
    )
    p.add_argument(
        "--show",
        action="store_true",
        help="Also open the plot window via matplotlib's default backend.",
    )
    return p.parse_args()


def _default_output(run_a: Path, run_b: Path) -> Path:
    return run_a / f"ab_vs_{run_b.name}.png"


def main() -> None:
    args = _parse_args()

    run_a = _load_run(args.run_a)
    run_b = _load_run(args.run_b)

    common = sorted(set(run_a.samples) & set(run_b.samples))
    paired = len(common) > 0

    _print_header(run_a, run_b, common, paired)

    if paired:
        ids_for_stats = common
        a_vecs = {m: run_a.metric_vector(ids_for_stats, m) for m, _, _ in _METRICS}
        b_vecs = {m: run_b.metric_vector(ids_for_stats, m) for m, _, _ in _METRICS}
    else:
        print(
            "No overlapping sample_ids between the two runs — falling back to "
            "independent-samples tests.",
        )
        a_vecs = {
            m: np.array([row[m] for row in run_a.samples.values()], dtype=float)
            for m, _, _ in _METRICS
        }
        b_vecs = {
            m: np.array([row[m] for row in run_b.samples.values()], dtype=float)
            for m, _, _ in _METRICS
        }

    all_stats: list[MetricStats] = [
        _compute_metric_stats(a_vecs[m], b_vecs[m], m, label, hib, paired=paired)
        for m, label, hib in _METRICS
    ]

    _print_metric_table(all_stats)
    _print_2sigma_bands(all_stats)

    label_a = _short_label(run_a.run_id)
    label_b = _short_label(run_b.run_id)
    output_path = args.output or _default_output(args.run_a, args.run_b)
    _plot_boxplots(all_stats, label_a, label_b, output_path, show=args.show)


if __name__ == "__main__":
    main()
