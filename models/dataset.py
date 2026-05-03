"""Dataset models for raw advisor–client transcripts."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TranscriptTurn(BaseModel):
    """Single utterance in a fact-find call."""

    speaker: str
    """Role id, e.g. ``\"advisor\"``, ``\"client1\"``, ``\"client2\"``."""

    text: str
    timestamp: str | None = None


class Transcript(BaseModel):
    """
    Full transcript with ordered turns.

    ``speakers`` lists role ids present in this recording (subset of advisor / client1 / client2),
    in canonical order for tooling: advisor first, then clients.
    """

    transcript_turns: list[TranscriptTurn]
    speakers: list[str] = Field(
        ...,
        description="Roles in this transcript, e.g. advisor, client1, client2.",
    )
    
    def to_text(self) -> str:
        return "\n".join([f"{turn.speaker}: {turn.text}" for turn in self.transcript_turns])
    
    def from_text(self, text: str) -> Transcript:
        turns = [TranscriptTurn(speaker=turn.split(":")[0], text=turn.split(":")[1]) for turn in text.split("\n")]
        return Transcript(transcript_turns=turns, speakers=[turn.speaker for turn in turns])
