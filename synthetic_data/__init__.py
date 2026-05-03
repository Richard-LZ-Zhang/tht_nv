"""
Synthetic data generation pipeline for advisor–client fact-find calls.

Pipeline stages (one LLM call per stage):

1. Generate a random ``CompleteCIFOutput`` (plausible scenario).
2. Write a short narrative paragraph about the client(s) situation.
3. Revise the CIF so it is fully consistent with the narrative
   (narrative is the source of truth for conflicting facts).
4. Generate a full ``Transcript`` conversation, conditioned on the
   revised CIF + narrative, with style borrowed from a real
   ground-truth transcript snippet.

Outputs are grouped into a :class:`SyntheticSample` and can be written
to disk via :func:`write_sample`.
"""

from .pipeline import SyntheticDataGenerator
from .sample import SyntheticSample, load_sample, write_sample
from .scenario import random_scenario, scenario_to_prompt_block

__all__ = [
    "SyntheticDataGenerator",
    "SyntheticSample",
    "load_sample",
    "random_scenario",
    "scenario_to_prompt_block",
    "write_sample",
]
