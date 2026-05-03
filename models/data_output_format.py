"""
Structured output schemas for Customer Information Form (CIF) extraction.

- ``SimpleCIFOutput``: topic buckets described in ``instructions.md``.
- ``CompleteCIFOutput``: sections and fields aligned with ``general_fact_find_template.pdf``.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# --- Instructions.md “representative subset” topics --------------------------------


class ContactDetails(BaseModel):
    """Contact details (instructions topic)."""

    phone: str | None = None
    email: str | None = None
    other: str | None = None


class SimpleCIFOutput(BaseModel):
    """
    High-level CIF buckets from the take-home instructions (personal info, topics list).

    Maps to the listed examples: personal information, contact, occupation, income,
    pension, net worth, family, goals.
    """

    full_name: str | None = None
    date_of_birth: str | None = None
    address: str | None = None
    citizenships: list[str] = Field(default_factory=list)
    contact_details: ContactDetails = Field(default_factory=ContactDetails)
    occupation_details: str | None = None
    income_details: str | None = None
    pension_details: str | None = None
    net_worth_and_structure: str | None = None
    family_situation: str | None = None
    financial_and_life_goals: str | None = None


# --- general_fact_find_template.pdf sections --------------------------------------


class ClientPersonalInformation(BaseModel):
    """Personal Details → Client 1 / Client 2 (Question / Answer columns)."""

    title: str | None = None
    first_name: str | None = None
    middle_names: str | None = None
    last_name: str | None = None
    known_as: str | None = None
    pronouns: str | None = None
    date_of_birth: str | None = None
    place_of_birth: str | None = None
    nationality: str | None = None
    gender: str | None = None
    legal_sex: str | None = None
    marital_status: str | None = None
    home_phone: str | None = None
    mobile_phone: str | None = None
    email_address: str | None = None


class CurrentAddress(BaseModel):
    """Current Address section."""

    ownership_status: str | None = None
    postcode: str | None = None
    house_name_or_number: str | None = None
    street_name: str | None = None
    address_line_3: str | None = None
    address_line_4: str | None = None
    town_city: str | None = None
    county: str | None = None
    country: str | None = None
    move_in_date: str | None = None
    previous_addresses: str | None = None


class Dependant(BaseModel):
    """Dependants & Children row."""

    name: str | None = None
    date_of_birth: str | None = None
    dependent_until: str | None = None


class EmploymentInformation(BaseModel):
    """Employment → Client 1 / Client 2."""

    country_domiciled: str | None = None
    resident_for_tax: str | None = None
    national_insurance_number: str | None = None
    employment_status: str | None = None
    desired_retirement_age: str | None = None
    occupation: str | None = None
    employer: str | None = None
    employment_started: str | None = None
    highest_rate_of_tax_paid: str | None = None
    notes: str | None = None


class IncomeEntry(BaseModel):
    """Incomes table row."""

    owner: str | None = None
    name: str | None = None
    amount: str | None = None
    frequency: str | None = None
    net_or_gross: str | None = None
    timeframe: str | None = None


class ExpenseEntry(BaseModel):
    """Expense category table row."""

    owner: str | None = None
    name: str | None = None
    amount: str | None = None
    frequency: str | None = None
    priority: str | None = None
    timeframe: str | None = None


class ExpensesSection(BaseModel):
    """Expenses (split subsections in template)."""

    loan_repayments: list[ExpenseEntry] = Field(default_factory=list)
    housing_expenses: list[ExpenseEntry] = Field(default_factory=list)
    # Skipping these for now just to keep simple

    # motoring_expenses: list[ExpenseEntry] = Field(default_factory=list)
    # personal_expenses: list[ExpenseEntry] = Field(default_factory=list)
    # professional_expenses: list[ExpenseEntry] = Field(default_factory=list)
    # miscellaneous_expenses: list[ExpenseEntry] = Field(default_factory=list)
    # notes: str | None = None


class PensionEntry(BaseModel):
    """Pensions table row."""

    owner: str | None = None
    plan_type: str | None = None
    provider: str | None = None
    value: str | None = None
    policy_number: str | None = None


class SavingsInvestmentEntry(BaseModel):
    """Savings and Investments table row."""

    owner: str | None = None
    investment_type: str | None = None
    provider: str | None = None
    value: str | None = None


class OtherAssetEntry(BaseModel):
    """Other Assets table row."""

    owner: str | None = None
    description: str | None = None
    current_value: str | None = None
    original_value: str | None = None


class LoanMortgageEntry(BaseModel):
    """Loans & Mortgages table row."""

    owner: str | None = None
    loan_type: str | None = None
    provider: str | None = None
    monthly_cost: str | None = None
    outstanding_value: str | None = None
    interest_rate: str | None = None
    special_rate: str | None = None
    final_payment: str | None = None


class HealthDetails(BaseModel):
    """Health Details → Client 1 / Client 2."""

    current_state_of_health: str | None = None
    state_of_health_explanation: str | None = None
    smoker: str | None = None
    cigarettes_per_day: str | None = None
    smoker_since: str | None = None
    long_term_care_needed: str | None = None
    long_term_care_explanation: str | None = None
    will_exists: str | None = None
    information_about_will: str | None = None
    power_of_attorney: str | None = None
    details_of_individual_with_power_of_attorney: str | None = None


class ProtectionPolicyEntry(BaseModel):
    """Protection Policies table row."""

    owner: str | None = None
    policy_type: str | None = None
    provider: str | None = None
    monthly_cost: str | None = None
    amount_assured: str | None = None
    in_trust: str | None = None
    assured_until: str | None = None


class CompleteCIFOutput(BaseModel):
    """
    Full fact-find template shape from ``general_fact_find_template.pdf``.

    List fields repeat table rows; optional ``*_notes`` mirror trailing Notes lines per section.
    The PDF ``Objectives`` page has no sub-fields in the template—stored as free text.
    """

    client_1: ClientPersonalInformation = Field(default_factory=ClientPersonalInformation)
    client_2: ClientPersonalInformation = Field(default_factory=ClientPersonalInformation)
    current_address: CurrentAddress = Field(default_factory=CurrentAddress)
    # Previous addresses skipped
    dependants: list[Dependant] = Field(default_factory=list)

    employment_client_1: EmploymentInformation = Field(default_factory=EmploymentInformation)
    employment_client_2: EmploymentInformation = Field(default_factory=EmploymentInformation)

    incomes: list[IncomeEntry] = Field(default_factory=list)
    incomes_notes: str | None = None

    expenses: ExpensesSection = Field(default_factory=ExpensesSection)

    pensions: list[PensionEntry] = Field(default_factory=list)
    pensions_notes: str | None = None

    savings_and_investments: list[SavingsInvestmentEntry] = Field(default_factory=list)
    savings_and_investments_notes: str | None = None

    # Skipping these for now just to keep simple
    # other_assets: list[OtherAssetEntry] = Field(default_factory=list)
    # other_assets_notes: str | None = None

    # loans_and_mortgages: list[LoanMortgageEntry] = Field(default_factory=list)
    # loans_and_mortgages_notes: str | None = None

    health_client_1: HealthDetails = Field(default_factory=HealthDetails)
    health_client_2: HealthDetails = Field(default_factory=HealthDetails)

    # protection_policies: list[ProtectionPolicyEntry] = Field(default_factory=list)
    # protection_policies_notes: str | None = None

    objectives: str | None = None


# Alias requested name (template is CIF / fact-find; same schema as CompleteCIFOutput).
CompleteCITOutput = CompleteCIFOutput
