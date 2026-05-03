#!/usr/bin/env python3
"""Parse synthetic transcript .txt files into JSON under ``dataset/gt_transcripts/``."""

from __future__ import annotations

import json
import sys

from constants import DATA_DIR, REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.transcript_parsing import parse_transcript_file  # noqa: E402

INPUT_FILES = (
    REPO_ROOT / "synthetic_transcript1.txt",
    REPO_ROOT / "synthetic_transcript2.txt",
)
OUT_DIR = DATA_DIR / "gt_transcripts"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in INPUT_FILES:
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = path.read_text(encoding="utf-8")
        tr = parse_transcript_file(raw)
        out_path = OUT_DIR / f"{path.stem}.json"
        out_path.write_text(
            json.dumps(tr.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {out_path} ({len(tr.transcript_turns)} turns, speakers={tr.speakers})")


if __name__ == "__main__":
    main()
