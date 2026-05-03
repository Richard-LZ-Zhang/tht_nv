"""Parse synthetic transcript text files into ``Transcript`` / ``TranscriptTurn``."""

from __future__ import annotations

import re
from typing import Any

from models.dataset import Transcript, TranscriptTurn

# Canonical ordering for the ``speakers`` field on ``Transcript``.
_SPEAKER_ORDER = ("advisor", "client1", "client2")

INLINE_TURN = re.compile(
    r"^(ADVISOR|CLIENT1|CLIENT2):\s*\[(\d{2}:\d{2}:\d{2})\]\s*(.*)$"
)
SPEAKER_HEADER = re.compile(r"^(ADVISOR|CLIENT|CLIENT1|CLIENT2):\s*$")
TIMESTAMP_LINE = re.compile(r"^\d{1,2}:\d{2}:\d{2}$")


def parse_simple_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Split YAML-like frontmatter (``---`` … ``---``) from body; extract title/date/participants."""
    meta: dict[str, Any] = {"title": None, "date": None, "participants": []}
    s = raw.lstrip()
    if not s.startswith("---"):
        return meta, raw
    end = s.find("\n---", 3)
    if end == -1:
        return meta, raw
    fm_block = s[3:end]
    body = s[end + 4 :].lstrip("\n")

    for line in fm_block.splitlines():
        stripped = line.strip()
        if stripped.startswith("title:"):
            meta["title"] = stripped[6:].strip()
        elif stripped.startswith("date:"):
            meta["date"] = stripped[5:].strip()

    lines = fm_block.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("- id:") or line.startswith("- id :"):
            pid = line.split("id:", 1)[1].strip()
            i += 1
            if i < len(lines) and "name:" in lines[i]:
                name = lines[i].split("name:", 1)[1].strip()
                meta["participants"].append({"id": pid, "name": name})
        i += 1

    return meta, body


def _normalize_block_speaker(label: str, *, single_client: bool) -> str:
    u = label.upper()
    if u == "ADVISOR":
        return "advisor"
    if u == "CLIENT1":
        return "client1"
    if u == "CLIENT2":
        return "client2"
    if u == "CLIENT":
        return "client1" if single_client else "client1"
    return "client1"


def parse_inline_timestamp_format(body: str) -> list[TranscriptTurn]:
    """
    Format: ``ROLE: [HH:MM:SS] text`` (one turn per line).

    CLIENT1 / CLIENT2 / ADVISOR.
    """
    turns: list[TranscriptTurn] = []
    for line in body.splitlines():
        line = line.rstrip("\n\r")
        if not line.strip():
            continue
        m = INLINE_TURN.match(line)
        if not m:
            continue
        role_raw, ts, text = m.group(1), m.group(2), m.group(3)
        role = _normalize_block_speaker(role_raw, single_client=False)
        turns.append(TranscriptTurn(speaker=role, timestamp=ts, text=text))
    return turns


def parse_block_timestamp_format(body: str, *, single_client: bool) -> list[TranscriptTurn]:
    """
    Format: speaker line, then repeating ``H:MM:SS`` / text lines until next speaker header.
    """
    turns: list[TranscriptTurn] = []
    lines = body.splitlines()
    i = 0

    while i < len(lines):
        raw = lines[i].rstrip("\n\r")
        m = SPEAKER_HEADER.match(raw.strip())
        if not m:
            i += 1
            continue

        role = _normalize_block_speaker(m.group(1), single_client=single_client)
        i += 1

        while i < len(lines):
            peek = lines[i].rstrip("\n\r")
            if SPEAKER_HEADER.match(peek.strip()):
                break
            if not peek.strip():
                i += 1
                continue
            if TIMESTAMP_LINE.match(peek.strip()):
                ts = peek.strip()
                i += 1
                text = ""
                if i < len(lines) and not SPEAKER_HEADER.match(lines[i].strip()):
                    text = lines[i].rstrip("\n\r")
                    i += 1
                turns.append(TranscriptTurn(speaker=role, timestamp=ts, text=text))
            else:
                i += 1

    return turns


def infer_single_client_from_participants(participants: list[dict[str, str]]) -> bool:
    """True if only one ``client`` id appears in frontmatter (joint vs solo meeting)."""
    n_client = sum(1 for p in participants if p.get("id") == "client")
    return n_client <= 1


def build_speakers_list(turns: list[TranscriptTurn]) -> list[str]:
    """Ordered subset of (advisor, client1, client2) that appear in ``turns``."""
    present = {t.speaker for t in turns}
    return [s for s in _SPEAKER_ORDER if s in present]


def parse_transcript_file(text: str) -> Transcript:
    """
    Auto-detect inline vs block format from body content.

    - If any line matches ``ADVISOR: [HH:MM:SS]``, use inline parser.
    - Otherwise use block parser; ``single_client`` is inferred from frontmatter when possible.
    """
    meta, body = parse_simple_frontmatter(text)
    single = infer_single_client_from_participants(meta.get("participants") or [])

    if any(INLINE_TURN.match(l.strip()) for l in body.splitlines() if l.strip()):
        turns = parse_inline_timestamp_format(body)
    else:
        turns = parse_block_timestamp_format(body, single_client=single)

    speakers = build_speakers_list(turns)
    return Transcript(
        transcript_turns=turns,
        speakers=speakers,
    )
