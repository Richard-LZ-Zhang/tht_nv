"""
Scenario-level diversification for synthetic CIF generation.

The random-CIF prompt alone is too under-constrained: OpenAI models converge
on a handful of default personas ("Daniel Hughes, 1982, UK software engineer")
and you end up with near-duplicate samples. We fix that by sampling a
concrete *scenario skeleton* from the per-sample RNG and injecting it into
the prompt as hard constraints. The model is then forced to generate names,
ages, jobs and finances consistent with those constraints, giving strong
across-sample variety without relying on model temperature or prompt nonces.

The scenario is a plain ``dict[str, str]`` so it serializes cleanly into
``meta.json`` for later inspection and filtering.
"""

from __future__ import annotations

import random
from typing import Mapping

# Household shapes drive which of client_2 / dependants get populated.
_HOUSEHOLDS: tuple[str, ...] = (
    "solo",
    "couple_no_dependants",
    "couple_with_dependants",
    "retired_couple",
    "single_parent",
)

_HOUSEHOLD_DESCRIPTIONS: Mapping[str, str] = {
    "solo": "single person, no partner, no dependants; client_2 left blank",
    "couple_no_dependants": "married or long-term couple, no dependants",
    "couple_with_dependants": "couple with 1–3 dependant children",
    "retired_couple": "retired couple; any adult children are no longer dependants",
    "single_parent": "single parent with 1–2 dependant children; client_2 left blank",
}

_AGE_BRACKETS: tuple[str, ...] = (
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65-74",
)

_WEALTH_TIERS: tuple[str, ...] = (
    "modest (tight monthly budget; little savings)",
    "middle (stable job, some pension, modest savings)",
    "affluent (comfortable income, multiple pensions, ISA / 401k etc.)",
    "high_net_worth (multiple properties, significant investments, sizeable pensions)",
)

_OCCUPATION_SECTORS: tuple[str, ...] = (
    "public sector / government",
    "technology / software",
    "finance / banking",
    "healthcare / medical",
    "education / academia",
    "skilled trades / construction",
    "retail / hospitality",
    "creative / media / marketing",
    "self-employed / small business owner",
    "engineering / manufacturing",
    "legal / professional services",
    "military / law enforcement",
    "non-profit / charity",
    "transport / logistics",
)

_COUNTRIES: tuple[str, ...] = ("US", "UK")


def random_scenario(rng: random.Random) -> dict[str, str]:
    """
    Sample a scenario skeleton from ``rng``.

    Returns a dict with at minimum: ``country``, ``household``,
    ``client_1_age_bracket``, ``wealth_tier``, ``client_1_occupation_sector``.
    Couple / retired-couple shapes additionally set
    ``client_2_age_bracket`` and ``client_2_occupation_sector``.
    """
    country = rng.choice(_COUNTRIES)
    household = rng.choice(_HOUSEHOLDS)

    if household == "retired_couple":
        age_1 = rng.choice(("55-64", "65-74"))
    else:
        age_1 = rng.choice(_AGE_BRACKETS)

    wealth = rng.choice(_WEALTH_TIERS)
    occ_1 = rng.choice(_OCCUPATION_SECTORS)

    scenario: dict[str, str] = {
        "country": country,
        "household": household,
        "client_1_age_bracket": age_1,
        "wealth_tier": wealth,
        "client_1_occupation_sector": occ_1,
    }

    if household in ("couple_no_dependants", "couple_with_dependants", "retired_couple"):
        # Second client in a couple is usually within ±1 bracket.
        age_brackets_idx = _AGE_BRACKETS.index(age_1)
        shift = rng.choice((-1, 0, 0, 1))
        idx2 = max(0, min(len(_AGE_BRACKETS) - 1, age_brackets_idx + shift))
        scenario["client_2_age_bracket"] = _AGE_BRACKETS[idx2]
        if household == "retired_couple":
            scenario["client_2_occupation_sector"] = "retired"
        else:
            scenario["client_2_occupation_sector"] = rng.choice(_OCCUPATION_SECTORS)

    return scenario


def scenario_to_prompt_block(scenario: Mapping[str, str]) -> str:
    """Render a scenario dict into a bullet-list prompt block."""
    lines: list[str] = []
    for key, raw_value in scenario.items():
        if key == "household":
            value = _HOUSEHOLD_DESCRIPTIONS.get(raw_value, raw_value)
        else:
            value = raw_value
        lines.append(f"- {key}: {value}")
    return "\n".join(lines)


__all__ = ["random_scenario", "scenario_to_prompt_block"]
