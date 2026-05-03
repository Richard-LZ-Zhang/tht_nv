"""Filesystem layout for one synthetic sample."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from models.data_output_format import CompleteCIFOutput
from models.dataset import Transcript


class SyntheticSample(BaseModel):
    """One end-to-end synthetic example: CIF + narrative + transcript."""

    sample_id: str
    seed: str
    model: str = Field(
        default="",
        description="Name of the OpenAI model used to generate this sample.",
    )
    scenario: dict[str, str] = Field(
        default_factory=dict,
        description="Scenario skeleton (country, household, age, wealth, occupations) "
        "used to constrain the random CIF generation step.",
    )
    narrative: str
    cif_initial: CompleteCIFOutput = Field(
        ...,
        description="Randomly generated CIF before narrative-based revision.",
    )
    cif: CompleteCIFOutput = Field(
        ...,
        description="Final CIF (ground truth) reconciled with the narrative.",
    )
    transcript: Transcript
    style_example_source: str = Field(
        default="",
        description="Name of the GT transcript used as the style reference.",
    )


def _write_json(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload + "\n", encoding="utf-8")


def write_sample(sample: SyntheticSample, sample_dir: Path) -> None:
    """Write one sample into ``sample_dir`` as separate files per artifact."""
    sample_dir.mkdir(parents=True, exist_ok=True)

    _write_json(
        sample_dir / "cif.json",
        sample.cif.model_dump_json(indent=2, by_alias=True),
    )
    _write_json(
        sample_dir / "cif_initial.json",
        sample.cif_initial.model_dump_json(indent=2, by_alias=True),
    )
    _write_json(
        sample_dir / "transcript.json",
        sample.transcript.model_dump_json(indent=2, by_alias=True),
    )
    (sample_dir / "narrative.txt").write_text(
        sample.narrative.strip() + "\n",
        encoding="utf-8",
    )
    meta = {
        "sample_id": sample.sample_id,
        "seed": sample.seed,
        "model": sample.model,
        "scenario": sample.scenario,
        "style_example_source": sample.style_example_source,
    }
    import json

    _write_json(sample_dir / "meta.json", json.dumps(meta, indent=2, ensure_ascii=False))


def load_sample(sample_dir: Path) -> SyntheticSample:
    """Read a sample written by :func:`write_sample` back into memory."""
    import json

    meta = json.loads((sample_dir / "meta.json").read_text(encoding="utf-8"))
    narrative = (sample_dir / "narrative.txt").read_text(encoding="utf-8").strip()
    cif = CompleteCIFOutput.model_validate_json(
        (sample_dir / "cif.json").read_text(encoding="utf-8"),
    )
    cif_initial = CompleteCIFOutput.model_validate_json(
        (sample_dir / "cif_initial.json").read_text(encoding="utf-8"),
    )
    transcript = Transcript.model_validate_json(
        (sample_dir / "transcript.json").read_text(encoding="utf-8"),
    )
    return SyntheticSample(
        sample_id=meta["sample_id"],
        seed=meta["seed"],
        model=meta.get("model", ""),
        scenario=meta.get("scenario", {}),
        narrative=narrative,
        cif_initial=cif_initial,
        cif=cif,
        transcript=transcript,
        style_example_source=meta.get("style_example_source", ""),
    )


__all__ = ["SyntheticSample", "write_sample", "load_sample"]
