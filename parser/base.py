"""Abstract base for transcript → ``CompleteCIFOutput`` pipelines."""

from __future__ import annotations

from abc import ABC, abstractmethod

from models.data_output_format import CompleteCIFOutput
from models.dataset import Transcript


class BaseCIFParser(ABC):
    """Contract for async extraction from a ``Transcript`` into structured CIF data."""

    @abstractmethod
    async def parse_transcript(self, transcript: Transcript) -> CompleteCIFOutput:
        """Fill a ``CompleteCIFOutput`` from one transcript."""

    @abstractmethod
    async def batch_parse_transcript(
        self,
        transcripts: list[Transcript],
    ) -> list[CompleteCIFOutput]:
        """
        Fill ``CompleteCIFOutput`` for each transcript.

        Implementations should preserve input order in the returned list.
        """
