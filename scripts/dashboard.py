#!/usr/bin/env python3
"""
Streamlit dashboard for browsing benchmark runs produced by ``scripts/run_benchmark.py``.

Lets you pick any run under ``DATA_DIR/benchmark_outputs/`` and any sample
within it, then shows the field-level eval scores side-by-side with the
**original** transcript / narrative / ground-truth CIF (loaded from the
input dataset paths recorded in each sample's ``meta.json``) plus the
parser's predicted CIF.

Run::

    uv run streamlit run scripts/dashboard.py

Optional: pass a different output root via the sidebar (defaults to
``DATA_DIR/benchmark_outputs``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Script bootstrap so ``streamlit run scripts/dashboard.py`` can import repo modules.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from constants import DATA_DIR, REPO_ROOT  # noqa: E402
from models.dataset import Transcript  # noqa: E402
from utils.benchmark import BENCHMARK_OUTPUTS_DIR  # noqa: E402

# --- Cached IO ----------------------------------------------------------------


# Per-file JSON/text reads can stay cached indefinitely — the path is the
# cache key, and benchmark artifacts are written once and never mutated.
@st.cache_data(show_spinner=False)
def _load_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _load_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


# Directory listings **must** have a TTL: new run folders appear on disk
# while Streamlit is running, and without this the sidebar would keep
# showing a stale list forever (the original cause of "my latest run
# isn't in the dashboard"). ``ttl=5`` gives us near-instant refresh with
# negligible I/O; users who want to force it can click "Refresh runs".
@st.cache_data(show_spinner=False, ttl=5)
def _list_runs(output_root: str) -> list[str]:
    root = Path(output_root)
    if not root.is_dir():
        return []
    return sorted(
        (p.name for p in root.iterdir() if p.is_dir() and (p / "summary.json").is_file()),
        reverse=True,
    )


@st.cache_data(show_spinner=False, ttl=5)
def _list_samples(run_dir: str) -> list[str]:
    samples_root = Path(run_dir) / "samples"
    if not samples_root.is_dir():
        return []
    return sorted(p.name for p in samples_root.iterdir() if p.is_dir())


def _resolve_input_path(p: str) -> Path:
    """Resolve a path stored in ``meta.json`` against ``REPO_ROOT`` if it's relative."""
    pp = Path(p)
    return pp if pp.is_absolute() else (REPO_ROOT / pp)


# --- Renderers ---------------------------------------------------------------


def _render_run_header(run_dir: Path) -> dict[str, Any]:
    summary = _load_json(str(run_dir / "summary.json"))

    st.subheader(f"Run: `{summary.get('run_id', run_dir.name)}`")

    cols = st.columns(5)
    cols[0].metric("Samples", summary.get("num_samples", 0))
    cols[1].metric("Overall", f"{summary.get('overall', 0.0):.3f}")
    cols[2].metric("Exact match", f"{summary.get('exact_match_avg', 0.0):.3f}")
    cols[3].metric("Embedding", f"{summary.get('embedding_avg', 0.0):.3f}")
    judge_model = summary.get("llm_judge_model")
    if judge_model:
        cols[4].metric(
            "LLM judge mistakes",
            f"{summary.get('llm_judge_mistakes_total', 0)} "
            f"(avg {summary.get('llm_judge_mistakes_avg', 0.0):.2f})",
            help=f"Judge model: {judge_model}",
        )
    else:
        cols[4].metric("LLM judge", "—", help="Judge disabled for this run.")

    with st.expander("Run config", expanded=False):
        st.json(
            {
                "parser_name": summary.get("parser_name"),
                "parser_kwargs": summary.get("parser_kwargs", {}),
                "embedding_model": summary.get("embedding_model"),
                "llm_judge_model": summary.get("llm_judge_model"),
                "input_dataset_dir": summary.get("input_dataset_dir"),
                "output_dir": summary.get("output_dir"),
                "timestamp": summary.get("timestamp"),
            },
            expanded=False,
        )

    section_avgs = summary.get("section_averages", {}) or {}
    if section_avgs:
        st.markdown("**Section averages**")
        sec_df = (
            pd.DataFrame(
                [{"section": k, "score": float(v)} for k, v in section_avgs.items()],
            )
            .sort_values("score", ascending=True)
            .reset_index(drop=True)
        )
        st.bar_chart(sec_df.set_index("section"), height=320, horizontal=True)

    per_sample = summary.get("samples", []) or []
    if per_sample:
        st.markdown("**Per-sample roll-ups**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "sample_id": s.get("sample_id"),
                        "generator_model": s.get("generator_model", ""),
                        "overall": s.get("overall", 0.0),
                        "exact_match": s.get("exact_match_avg", 0.0),
                        "embedding": s.get("embedding_avg", 0.0),
                        "llm_judge_mistakes": s.get("llm_judge_reported_mistakes", 0),
                        "input_sample_dir": s.get("input_sample_dir", ""),
                    }
                    for s in per_sample
                ],
            ),
            use_container_width=True,
            hide_index=True,
        )

    return summary


def _score_color(val: float) -> str:
    """Cell background color: red→yellow→green by score."""
    try:
        v = float(val)
    except (TypeError, ValueError):
        return ""
    if v >= 0.8:
        return "background-color: #d4edda"
    if v >= 0.5:
        return "background-color: #fff3cd"
    return "background-color: #f8d7da"


def _eval_dataframe(eval_payload: dict[str, Any]) -> pd.DataFrame:
    rows = eval_payload.get("field_scores", []) or []
    if not rows:
        return pd.DataFrame(columns=["section", "path", "metric", "score", "output_value", "gt_value"])
    df = pd.DataFrame(rows)
    df["section"] = df["path"].map(lambda p: str(p).split(".", 1)[0].split("[", 1)[0])
    return df[["section", "path", "metric", "score", "output_value", "gt_value"]]


def _render_field_scores(eval_payload: dict[str, Any]) -> None:
    df = _eval_dataframe(eval_payload)

    if df.empty:
        st.info("No field scores in this eval.json.")
        return

    sections = sorted(df["section"].unique().tolist())
    metrics = sorted(df["metric"].unique().tolist())

    f_cols = st.columns([2, 2, 3, 2])
    sel_sections = f_cols[0].multiselect("Section", sections, default=sections)
    sel_metrics = f_cols[1].multiselect("Metric", metrics, default=metrics)
    score_range = f_cols[2].slider("Score range", 0.0, 1.0, (0.0, 1.0), step=0.05)
    only_failures = f_cols[3].checkbox("Only score < 1.0", value=False)

    mask = (
        df["section"].isin(sel_sections)
        & df["metric"].isin(sel_metrics)
        & df["score"].between(score_range[0], score_range[1])
    )
    if only_failures:
        mask &= df["score"] < 1.0

    filtered = df.loc[mask].reset_index(drop=True)

    summary_cols = st.columns(4)
    summary_cols[0].metric("Rows shown", len(filtered))
    summary_cols[1].metric(
        "Mean score",
        f"{(filtered['score'].mean() if not filtered.empty else 0.0):.3f}",
    )
    summary_cols[2].metric(
        "Exact-match mean",
        f"{filtered.loc[filtered['metric'] == 'exact_match', 'score'].mean():.3f}"
        if (filtered["metric"] == "exact_match").any()
        else "—",
    )
    summary_cols[3].metric(
        "Embedding mean",
        f"{filtered.loc[filtered['metric'] == 'embedding', 'score'].mean():.3f}"
        if (filtered["metric"] == "embedding").any()
        else "—",
    )

    styled = filtered.style.format({"score": "{:.3f}"}).map(_score_color, subset=["score"])
    st.dataframe(styled, use_container_width=True, hide_index=True, height=520)


def _render_judge_issues(eval_payload: dict[str, Any]) -> None:
    """Collapsed panel with the LLM judge's per-section issues, grouped by section."""
    issues = eval_payload.get("llm_judge_issues") or []
    count = int(eval_payload.get("llm_judge_reported_mistakes", 0))

    label = f"LLM judge · {count} issue(s)"
    with st.expander(label, expanded=count > 0):
        if not issues:
            st.info(
                "No issues reported. This happens when every section scored 1.0, "
                "or when the judge was disabled for this run.",
            )
            return

        by_section: dict[str, list[str]] = {}
        for issue in issues:
            section = str(issue.get("section", "")) or "(unknown)"
            explanation = str(issue.get("explanation", "")).strip()
            if explanation:
                by_section.setdefault(section, []).append(explanation)

        st.markdown("**Issues by section**")
        counts_df = (
            pd.DataFrame(
                [{"section": k, "issues": len(v)} for k, v in by_section.items()],
            )
            .sort_values("issues", ascending=False)
            .reset_index(drop=True)
        )
        st.dataframe(counts_df, use_container_width=True, hide_index=True, height=min(320, 40 + 36 * len(counts_df)))

        for section in sorted(by_section):
            explanations = by_section[section]
            st.markdown(f"**`{section}`** — {len(explanations)} issue(s)")
            for expl in explanations:
                st.markdown(f"- {expl}")


def _render_transcript(transcript_payload: dict[str, Any]) -> None:
    transcript = Transcript.model_validate(transcript_payload)
    n_turns = len(transcript.transcript_turns)
    st.caption(f"{n_turns} turns · speakers: {', '.join(transcript.speakers) or '—'}")
    if n_turns == 0:
        st.info("Transcript has no turns.")
        return
    st.text_area(
        "Transcript",
        value=transcript.to_text(),
        height=600,
        label_visibility="collapsed",
    )


def _render_sample(run_dir: Path, sample_id: str) -> None:
    sample_dir = run_dir / "samples" / sample_id
    meta = _load_json(str(sample_dir / "meta.json"))
    eval_payload = _load_json(str(sample_dir / "eval.json"))
    predicted_cif = _load_json(str(sample_dir / "predicted_cif.json"))

    input_files = meta.get("input_files", {}) or {}
    input_sample_dir = meta.get("input_sample_dir", "")

    st.subheader(f"Sample: `{sample_id}`")

    head_cols = st.columns([3, 3, 3, 3, 3])
    head_cols[0].metric("Overall", f"{eval_payload.get('overall', 0.0):.3f}")
    head_cols[1].metric("Exact match", f"{eval_payload.get('exact_match_avg', 0.0):.3f}")
    head_cols[2].metric("Embedding", f"{eval_payload.get('embedding_avg', 0.0):.3f}")
    head_cols[3].metric(
        "Judge mistakes",
        int(eval_payload.get("llm_judge_reported_mistakes", 0)),
        help="Issues flagged by the LLM judge across all imperfect sections "
        "for this sample (0 when the judge is disabled).",
    )
    head_cols[4].metric("Generator", meta.get("generator_model", "—"))

    with st.expander("Sample meta (scenario, seed, input paths)", expanded=False):
        st.json(meta, expanded=False)

    _render_judge_issues(eval_payload)

    st.caption(f"Input sample dir: `{input_sample_dir or '—'}`")

    left, right = st.columns([5, 4], gap="large")

    with left:
        st.markdown("### Field scores (`eval.json`)")
        _render_field_scores(eval_payload)

    with right:
        tab_pred, tab_gt, tab_tr, tab_narr, tab_raw = st.tabs(
            ["Predicted CIF", "Ground-truth CIF", "Transcript", "Narrative", "Raw eval.json"],
        )

        with tab_pred:
            st.json(predicted_cif, expanded=False)

        with tab_gt:
            gt_path = input_files.get("cif", "")
            resolved = _resolve_input_path(gt_path) if gt_path else None
            if resolved is None or not resolved.is_file():
                st.warning(f"Ground-truth CIF not found at `{gt_path}` (resolved: `{resolved}`).")
            else:
                st.caption(f"Loaded from `{gt_path}`")
                st.json(_load_json(str(resolved)), expanded=False)

        with tab_tr:
            tr_path = input_files.get("transcript", "")
            resolved = _resolve_input_path(tr_path) if tr_path else None
            if resolved is None or not resolved.is_file():
                st.warning(f"Transcript not found at `{tr_path}` (resolved: `{resolved}`).")
            else:
                st.caption(f"Loaded from `{tr_path}`")
                _render_transcript(_load_json(str(resolved)))

        with tab_narr:
            narr_path = input_files.get("narrative", "")
            resolved = _resolve_input_path(narr_path) if narr_path else None
            if resolved is None or not resolved.is_file():
                st.warning(f"Narrative not found at `{narr_path}` (resolved: `{resolved}`).")
            else:
                st.caption(f"Loaded from `{narr_path}`")
                st.write(_load_text(str(resolved)))

        with tab_raw:
            st.json(eval_payload, expanded=False)


# --- App ---------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="CIF Benchmark Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("CIF Benchmark Dashboard")

    with st.sidebar:
        st.markdown("### Source")
        output_root_str = st.text_input(
            "Benchmark output root",
            value=str(BENCHMARK_OUTPUTS_DIR),
            help="Directory containing run folders (each with summary.json + samples/).",
        )
        output_root = Path(output_root_str).expanduser()

        if st.button(
            "Refresh runs",
            help="Invalidate the cached run / sample listing and re-scan the "
            "output root. Click this after finishing a new benchmark.",
            use_container_width=True,
        ):
            _list_runs.clear()
            _list_samples.clear()
            st.rerun()

        runs = _list_runs(str(output_root))
        if not runs:
            st.error(f"No runs with `summary.json` found under {output_root}.")
            st.stop()
        run_name = st.selectbox("Run", runs, index=0)
        run_dir = output_root / run_name

        sample_ids = _list_samples(str(run_dir))
        if not sample_ids:
            st.warning("This run has no `samples/` folder.")
            sample_id = None
        else:
            sample_id = st.selectbox("Sample", sample_ids, index=0)

        st.divider()
        st.caption(
            f"Repo root: `{REPO_ROOT}`\n\n"
            f"Default benchmark dir: `{DATA_DIR / 'benchmark_outputs'}`",
        )

    _render_run_header(run_dir)

    if sample_id is not None:
        st.divider()
        _render_sample(run_dir, sample_id)


if __name__ == "__main__":
    main()
