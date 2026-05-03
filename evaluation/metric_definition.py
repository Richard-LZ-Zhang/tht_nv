"""
Per-field metric choice for ``CompleteCIFOutput`` evaluation.

Shape::

    {
        "<section_path>": "exact_match" | "embedding" | "ignore"  # scalar fields
        | { "<field>": "exact_match" | "embedding" | "ignore", ... }  # object / list-of-rows
    }

Section paths use dot notation for nested attributes (``expenses.loan_repayments``).
For list sections (``incomes``, ``dependants``, …) the dict applies to each row;
``LIST_ALIGNMENT_KEYS`` below tells the evaluator how to pair output rows with
ground-truth rows before scoring per-field.

Heuristic: short structured strings (names, dates, codes, amounts, owner tags)
use ``exact_match``; anything inherently free-form (notes, explanations,
objectives, previous addresses) uses ``embedding``. Fields that are too fuzzy
or uninformative to score reliably (e.g. ``title`` "Mr" vs "Mrs", expense
``priority``) are marked ``"ignore"`` so they're skipped entirely — they
contribute no field score, no section-average weight, and are not surfaced
to the LLM judge.
"""

from __future__ import annotations

from typing import Any

MetricName = str  # "exact_match" | "embedding" | "ignore"

_CLIENT_PERSONAL_INFO_METRICS: dict[str, MetricName] = {
    "title": "ignore",
    "first_name": "exact_match",
    "middle_names": "exact_match",
    "last_name": "exact_match",
    "known_as": "exact_match",
    "pronouns": "exact_match",
    "date_of_birth": "exact_match",
    "place_of_birth": "exact_match",
    "nationality": "exact_match",
    "gender": "exact_match",
    "legal_sex": "exact_match",
    "marital_status": "exact_match",
    "home_phone": "exact_match",
    "mobile_phone": "exact_match",
    "email_address": "exact_match",
}

_EMPLOYMENT_METRICS: dict[str, MetricName] = {
    "country_domiciled": "exact_match",
    "resident_for_tax": "exact_match",
    "national_insurance_number": "exact_match",
    "employment_status": "exact_match",
    "desired_retirement_age": "exact_match",
    "occupation": "exact_match",
    "employer": "exact_match",
    "employment_started": "exact_match",
    "highest_rate_of_tax_paid": "exact_match",
    "notes": "embedding",
}

_HEALTH_METRICS: dict[str, MetricName] = {
    "current_state_of_health": "exact_match",
    "state_of_health_explanation": "embedding",
    "smoker": "exact_match",
    "cigarettes_per_day": "exact_match",
    "smoker_since": "exact_match",
    "long_term_care_needed": "exact_match",
    "long_term_care_explanation": "embedding",
    "will_exists": "exact_match",
    "information_about_will": "embedding",
    "power_of_attorney": "exact_match",
    "details_of_individual_with_power_of_attorney": "embedding",
}

_INCOME_ROW_METRICS: dict[str, MetricName] = {
    "owner": "exact_match",
    "name": "exact_match",
    "amount": "exact_match",
    "frequency": "exact_match",
    "net_or_gross": "exact_match",
    "timeframe": "exact_match",
}

_EXPENSE_ROW_METRICS: dict[str, MetricName] = {
    "owner": "exact_match",
    "name": "exact_match",
    "amount": "exact_match",
    "frequency": "exact_match",
    "priority": "ignore",
    "timeframe": "exact_match",
}

METRIC_DEFINITION: dict[str, Any] = {
    "client_1": _CLIENT_PERSONAL_INFO_METRICS,
    "client_2": _CLIENT_PERSONAL_INFO_METRICS,
    "current_address": {
        "ownership_status": "exact_match",
        "postcode": "exact_match",
        "house_name_or_number": "exact_match",
        "street_name": "exact_match",
        "address_line_3": "exact_match",
        "address_line_4": "exact_match",
        "town_city": "exact_match",
        "county": "exact_match",
        "country": "exact_match",
        "move_in_date": "exact_match",
        "previous_addresses": "embedding",
    },
    "dependants": {
        "name": "exact_match",
        "date_of_birth": "exact_match",
        "dependent_until": "exact_match",
    },
    "employment_client_1": _EMPLOYMENT_METRICS,
    "employment_client_2": _EMPLOYMENT_METRICS,
    "incomes": _INCOME_ROW_METRICS,
    "incomes_notes": "embedding",
    "expenses.loan_repayments": _EXPENSE_ROW_METRICS,
    "expenses.housing_expenses": _EXPENSE_ROW_METRICS,
    "pensions": {
        "owner": "exact_match",
        "plan_type": "exact_match",
        "provider": "exact_match",
        "value": "exact_match",
        "policy_number": "exact_match",
    },
    "pensions_notes": "embedding",
    "savings_and_investments": {
        "owner": "exact_match",
        "investment_type": "exact_match",
        "provider": "exact_match",
        "value": "exact_match",
    },
    "savings_and_investments_notes": "embedding",
    "health_client_1": _HEALTH_METRICS,
    "health_client_2": _HEALTH_METRICS,
    "objectives": "embedding",
}

# Key fields used to pair rows in list sections before per-field scoring.
LIST_ALIGNMENT_KEYS: dict[str, tuple[str, ...]] = {
    "dependants": ("name",),
    "incomes": ("owner", "name"),
    "expenses.loan_repayments": ("owner", "name"),
    "expenses.housing_expenses": ("owner", "name"),
    "pensions": ("owner", "provider"),
    "savings_and_investments": ("owner", "provider"),
}


__all__ = ["METRIC_DEFINITION", "LIST_ALIGNMENT_KEYS", "MetricName"]
