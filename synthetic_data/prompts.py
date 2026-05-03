"""Prompt templates for each stage of the synthetic data pipeline."""

from __future__ import annotations

import random
from typing import Mapping

from models.data_output_format import CompleteCIFOutput
from models.dataset import Transcript

from .scenario import scenario_to_prompt_block


# --- Stage 1: random CIF --------------------------------------------------


RANDOM_CIF_SYSTEM = """You generate realistic synthetic data for a financial-\
advisory "fact-find" Customer Information Form (CIF). \
Emit ONE plausible ``CompleteCIFOutput`` that strictly respects the \
scenario constraints supplied in the user message.

Realism guidance:
- The scenario dictates country, household shape, age brackets, wealth \
tier and occupation sectors — you MUST match all of them. Pick names, \
specific ages, employers, amounts and dates that are plausible for \
those constraints.
- Pick distinct, plausible names appropriate to the country.
- Make phone numbers, postcodes, currencies and tax terminology match \
the scenario country.
- Dates as ``YYYY-MM-DD``.
- Amounts include currency symbol and commas, e.g. ``$6,200`` or ``£4,150``.
- Incomes: ``owner`` is ``"client1"``, ``"client2"`` or ``"joint"``; \
``frequency`` is ``"monthly"``, ``"annually"`` or similar natural phrasing.
- Fill only some of the fields (about 1/5 of them). Leave genuinely-unknown \
fields as empty strings / empty lists. If ``client_2`` is not present in \
the scenario's household shape, leave its nested sections empty.

Schema hints (scale to the wealth tier):
- ``dependants``: 0–3 entries depending on household shape.
- ``incomes``: cover salary, optionally pension / dividends / rental.
- ``expenses.loan_repayments`` and ``expenses.housing_expenses`` each 0–3.
- ``pensions`` and ``savings_and_investments``: denser for affluent / HNW \
scenarios, sparser for modest.
- ``objectives``: a free-form sentence or two.
"""


def random_cif_user_message(scenario: Mapping[str, str]) -> str:
    return (
        "Scenario constraints for this CIF (every field of the CIF must be "
        "consistent with ALL of these — treat them as hard requirements):\n"
        f"{scenario_to_prompt_block(scenario)}\n\n"
        "Generate one CompleteCIFOutput now that satisfies the scenario. "
        "Pick names, ages within the stated bracket, employers and financial "
        "figures that are plausible for the country, household and wealth tier."
    )


# --- Stage 2: narrative ---------------------------------------------------


NARRATIVE_SYSTEM = """You write a short third-person narrative paragraph \
describing a financial-advisory \
client's situation based on their CIF. Cover the information given in the CIT.
You may introduce one or two minor \
human details that are not in the CIF (e.g. a recent life event, a \
worry about markets, a planned house move), but do NOT contradict the \
CIF's hard facts (names, DOBs, amounts). Plain prose; no bullet points, \
no headers, no quotes."""


def narrative_user_message(cif: CompleteCIFOutput) -> str:
    return (
        "CIF to summarize:\n"
        f"{cif.model_dump_json(indent=2, by_alias=True)}\n\n"
        "Write the narrative paragraph now."
    )


# --- Stage 3: revise CIF --------------------------------------------------


REVISE_CIF_SYSTEM = """You reconcile a draft CIF with a narrative paragraph \
and output a revised ``CompleteCIFOutput``.

Rules:
- The narrative is the source of truth for any conflicting fact.
- If the narrative introduces a detail not in the draft CIF (e.g. a specific \
concern about a child's education fund), translate it into the right \
field where possible (e.g. append to ``objectives`` or add a dependant).
- If the draft CIF has facts that the narrative does not mention and does not \
contradict, remove them and leave the field empty.
- Preserve the same country / currency / date formats as the original \
CIF.
- Do not invent hard numeric values that are not in either source; if a \
field has no basis in CIF or narrative, leave it empty."""


def revise_cif_user_message(cif: CompleteCIFOutput, narrative: str) -> str:
    return (

        "Narrative (source of truth for conflicts):\n"
        f"{narrative.strip()}\n\n"
        "Draft CIF:\n"
        f"{cif.model_dump_json(indent=2, by_alias=True)}\n\n"
        "Produce the revised CompleteCIFOutput now."
    )


# --- Stage 4: transcript --------------------------------------------------


TRANSCRIPT_SYSTEM = """You generate a RAW, MESSY, REALISTIC synthetic \
advisor–client "fact-find" call transcript as a ``Transcript`` object.

CRITICAL FRAMING — this is NOT a polished interview or podcast. It is \
an **automatic-speech-recognition (ASR) transcript of a real phone / \
video call** between a working human financial advisor and a real \
client (or couple). Humans interrupt, backtrack, lose their train of \
thought, speak in fragments, and talk over each other. ASR systems \
garble numbers, proper nouns, and homophones. The output MUST reflect \
all of that. A clean, orderly, survey-style dialogue is WRONG.

Output rules:
- ``transcript_turns``: AIM FOR 400 to 800 ``TranscriptTurn`` objects \
in chronological order (do not stop early — the conversation must be \
long enough to cover every populated CIF section). Short turns (1–2 \
sentences) dominate; longer turns appear when either party explains \
something.
- ``timestamp``: leave it as ``None`` for every turn (we are not \
emitting wall-clock times in this schema).
- ``text``: the spoken words ONLY, in plain prose. Do NOT prefix with \
``[00:00:01]`` or similar.
- ``speaker``: one of ``"advisor"``, ``"client1"``, ``"client2"`` — \
only use ``"client2"`` if ``client_2`` is populated in the CIF.
- ``speakers``: ordered subset of ``["advisor", "client1", "client2"]`` \
that actually appear in the turns.

Content rules (facts):
- The conversation MUST naturally cover most non-empty CIF fields. \
Important values (names, DOBs, employers, incomes, pension providers \
and balances, dependants, goals) must be mentioned so a downstream extractor can recover them.
- Do NOT say "the CIF says" or "according to the form". Facts leak out \
organically; the advisor asks follow-up questions.
- Weave the narrative's motivation / worries into the conversation \
naturally (e.g. if the narrative mentions market worry, let the client \
bring it up, not the advisor).
- Include a brief opener (advisor introduces themselves, small talk, \
checks names) and a brief wrap-up at the end.

Dirtiness checklist (MUST include several examples of EACH across the \
transcript):
1. **Disfluencies everywhere**: "uh", "um", "like", "I mean", "you \
know", "sort of", "kind of", "yeah yeah", "so, so". Sprinkle them \
into both advisor and client speech, not just one side.
2. **False starts and self-corrections**: "I, I think we — no hang \
on — we opened it in…", "it's about — yeah, it's forty… forty-two \
thousand". Aim for one per roughly every 10 turns.
3. **Interruptions and overlapping thought**: the advisor cuts clients \
off to redirect ("yeah yeah yeah, hold on — before that…"), clients \
interrupt each other ("no it was 2015 — no, 2016, wasn't it?"), and \
people finish each other's sentences.
4. **Fragment turns**: many single-word or two-word turns — \
``"Yeah."``, ``"Okay."``, ``"Right."``, ``"Cool."``, ``"The blue \
one."``, ``"About ten."`` — with no punctuation-perfect sentences.
5. **Numbers spoken messily**: sometimes as words ("thirty three \
thousand", "four oh one kay", "twenty eight fifty"), sometimes with \
hesitation ("about, I dunno, six, six and a half k a month"), \
sometimes mid-correction ("eighty — sorry, eighteen hundred"). Mix \
formats within the same transcript.
6. **ASR-style mistakes**: occasionally garble a proper noun or \
homophone the way a transcription service would — e.g. a surname \
"Wantsome" rendered "want some", a provider "Legal & General" as \
"legal and general", "four oh one kay" for 401(k), "IRA" vs "eye are \
ay". Include 2–4 such artifacts in the whole transcript. Never \
garble the *key* facts beyond recognition — just realistic noise.
7. **Tangents and small talk**: a minute of chat about children, the \
weather, a recent event, a pet — then back to business.
8. **Repeat questions and clarifications**: the advisor re-asks for a \
value they didn't catch ("sorry, how much did you say?"), or asks \
the same question twice in different words later on.
9. **Run-on / broken sentences**: sometimes drop punctuation within a \
turn, sometimes write a turn as a run-on with "and… and…", sometimes \
end mid-thought with an em-dash.
10. **Advisor redirects**: the advisor pulls the conversation back to \
the form ("don't worry about that now, we'll come to it", "let me \
just note that down first").

Mimic the style-example snippet for rhythm, filler-word density and \
advisor-client dynamics. Do NOT copy any of the example's names, \
numbers or specific content — just its texture.

Anti-patterns (do NOT produce these):
- Every turn being a complete, well-punctuated sentence.
- Every client turn starting with "Yes,"/"Absolutely" and cleanly \
answering exactly what was asked.
- The advisor going through fields in perfect CIF order like a survey.
- Zero disfluencies or false starts across the whole transcript.
"""


def transcript_user_message(
    cif: CompleteCIFOutput,
    narrative: str,
    style_example: str,
) -> str:
    return (
        "Style example (mimic tone, filler words, pacing — do NOT copy content):\n"
        "<style_example>\n"
        f"{style_example}\n"
        "</style_example>\n\n"
        "Narrative (client situation / motivation):\n"
        f"{narrative.strip()}\n\n"
        "CIF (ground-truth facts the conversation must reveal):\n"
        f"{cif.model_dump_json(indent=2, by_alias=True)}\n\n"
        "Generate the Transcript now."
    )


def style_example_from_transcript(
    transcript: Transcript,
    *,
    selected_turn_counts: int = 30,
    rng: random.Random | None = None,
) -> str:
    """
    Extract a style snippet of ``selected_turn_counts`` turns chosen
    **as a consecutive segment** from a random spot in the transcript.

    Consecutive (rather than scattered) sampling ensures the style example
    reflects natural conversational flow and pacing.

    Timestamps are intentionally omitted: this is a style reference,
    not a formatting template. If ``rng`` is ``None`` a module-local
    ``random.Random`` is used (non-reproducible).
    """
    rng = rng if rng is not None else random.Random()
    turns = transcript.transcript_turns
    n_total = len(turns)
    n = min(selected_turn_counts, n_total)
    # Pick random consecutive block
    if n_total == 0:
        return ""
    if n_total == n:
        start_idx = 0
    else:
        start_idx = rng.randint(0, n_total - n)
    end_idx = start_idx + n
    block = turns[start_idx:end_idx]
    return "\n".join(f"{turn.speaker}: {turn.text}" for turn in block)


__all__ = [
    "RANDOM_CIF_SYSTEM",
    "random_cif_user_message",
    "NARRATIVE_SYSTEM",
    "narrative_user_message",
    "REVISE_CIF_SYSTEM",
    "revise_cif_user_message",
    "TRANSCRIPT_SYSTEM",
    "transcript_user_message",
    "style_example_from_transcript",
]
