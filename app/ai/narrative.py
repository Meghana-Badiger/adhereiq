"""Risk narratives: a short plain-English explanation of ONE patient's model risk.

Responsible-AI design:
- Grounded: the LLM sees only this patient's baseline facts (no outcomes, no other patients).
- Checked in code: no medical-advice words, and every number must come from the facts.
- Disclaimer is appended by code (not left to the LLM).
- Fallback: if the LLM fails, is out of quota, or breaks a rule, a template is used.

Usage (from the app folder):  python -m ai.narrative <patient_id>   (default: highest-risk patient)
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass

import pandas as pd

from ai.llm import generate, make_client, model_chain

DISCLAIMER = ("Synthetic data. These are statistical risk signals from a model, "
              "not a clinical assessment or medical advice.")

TIER_MEANING = {"High": "top 20% of risk scores", "Medium": "next 30% of risk scores",
                "Low": "lowest 50% of risk scores"}

# Model feature names (from SHAP) -> plain English.
FACTOR_LABELS = {
    "income": "household income", "latest_hba1c": "HbA1c (blood sugar control)",
    "latest_bmi": "BMI", "latest_systolic_bp": "systolic blood pressure", "age": "age",
    "is_female": "sex", "years_with_diabetes": "years with diabetes",
    "n_active_meds": "number of other medicines", "n_active_conditions": "number of active conditions",
    "has_social_isolation": "social isolation", "on_insulin": "insulin use",
    "n_visits_365d": "healthcare visits in the past year", "n_er_visits_365d": "emergency visits in the past year",
    "days_since_last_hba1c": "time since the last HbA1c test",
}
MISSING = "not recorded"

# Words that would turn an explanation into medical advice.
ADVICE_PATTERN = re.compile(
    r"\b(dose|dosage|dosing|mg|prescrib\w*|stop taking|start taking|switch(?:ing)? to|"
    r"discontinue (?:the|their|his|her)|increase (?:the|their) |decrease (?:the|their) |diagnos\w*|should take)\b",
    re.IGNORECASE,
)

PROMPT = """You explain a machine-learning risk score to a care coordinator.
Write 3 to 4 short sentences in plain English about why this patient was flagged.

Rules:
- Use ONLY the facts below. Do not invent any number, history or condition.
- Mention the risk tier, the score and the top model drivers in plain words.
- Describe drivers as statistical signals ("associated with higher risk"), not causes.
- Do NOT give medical advice: no doses, prescriptions, diagnoses or treatment changes.
- Do NOT add a disclaimer; it is added separately.

Facts:
{facts}

Explanation:"""


@dataclass
class Narrative:
    patient_id: str
    text: str
    source: str          # "llm:<model>" or "template"
    note: str | None = None


def _fmt(value) -> str:
    if value is None or pd.isna(value):
        return MISSING                       # e.g. no valid HbA1c before therapy start
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def patient_facts(row: pd.Series) -> dict[str, str]:
    """Baseline facts only. Outcomes (pdc, outcome_365, persistence_days) are NOT used:
    they happen after the prediction and would leak the future."""
    drivers = []
    for f in (x.strip() for x in str(row["top_risk_factors"]).split(",") if x.strip()):
        label = FACTOR_LABELS.get(f, f.replace("_", " "))
        if f == "latest_hba1c" and pd.isna(row["hba1c"]):
            label = "no valid HbA1c result on record"   # missing value itself drives the score
        drivers.append(label)
    return {
        "risk tier": f"{row['risk_tier']} ({TIER_MEANING.get(row['risk_tier'], '')})",
        "risk score (probability of stopping within 1 year)": f"{row['risk_score']:.2f}",
        "top model drivers": ", ".join(drivers),
        "age": _fmt(row["age"]),
        "sex": {"F": "female", "M": "male"}.get(row["gender"], str(row["gender"])),
        "household income (USD/year)": f"{int(row['income']):,}",
        "HbA1c (%)": _fmt(row["hba1c"]),
        "BMI": _fmt(row["bmi"]),
        "other medicines": _fmt(row["other_medications"]),
        "on insulin": "yes" if row["on_insulin"] == 1 else "no",
        "socially isolated": "yes" if row["socially_isolated"] == 1 else "no",
        "emergency visits last year": _fmt(row["er_visits_last_year"]),
    }


def facts_text(facts: dict[str, str]) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in facts.items())


def _numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", text)}


def check_narrative(text: str, facts: dict[str, str]) -> str | None:
    """Return a reason if the text breaks a rule, else None."""
    if not text.strip():
        return "empty response"
    advice = ADVICE_PATTERN.search(text)
    if advice:
        return f"medical-advice wording: '{advice.group(0)}'"
    allowed = _numbers(facts_text(facts)) | {1.0}   # "1 year" style wording
    allowed |= {round(a * 100, 2) for a in allowed if a < 1}   # 0.63 may be written as 63%
    invented = [n for n in _numbers(text) if not any(abs(n - a) < 0.006 for a in allowed)]
    if invented:
        return f"number not in the facts: {invented[0]:g}"
    return None


def template_narrative(facts: dict[str, str]) -> str:
    """Deterministic fallback built only from the facts."""
    tier, _, meaning = facts["risk tier"].partition(" (")
    return (f"This patient is in the {tier} risk tier ({meaning} with a score of "
            f"{facts['risk score (probability of stopping within 1 year)']}. "
            f"The model's main drivers for this patient are: {facts['top model drivers']}. "
            f"Profile: age {facts['age']}, {facts['sex']}, HbA1c {facts['HbA1c (%)'] + ('' if facts['HbA1c (%)'] == MISSING else '%')}, "
            f"BMI {facts['BMI']}, socially isolated: {facts['socially isolated']}.")


def explain(row: pd.Series, client=None, models: list[str] | None = None,
            use_llm: bool = True) -> Narrative:
    facts = patient_facts(row)
    note = None
    if not use_llm:
        return Narrative(row["patient_id"], f"{template_narrative(facts)}\n\n{DISCLAIMER}", "template")
    try:
        client = client or make_client()
        text, model = generate(client, models or model_chain(), PROMPT.format(facts=facts_text(facts)), 0.2)
        text = text.strip()
        problem = check_narrative(text, facts)
        if problem is None:
            return Narrative(row["patient_id"], f"{text}\n\n{DISCLAIMER}", f"llm:{model}")
        note = f"LLM output rejected ({problem}); used template."
    except Exception as e:  # quota, network, missing key...
        note = f"LLM unavailable ({type(e).__name__}); used template."
    return Narrative(row["patient_id"], f"{template_narrative(facts)}\n\n{DISCLAIMER}", "template", note)


if __name__ == "__main__":
    from ai.text_to_sql import DATA_PATH

    cohort = pd.read_parquet(DATA_PATH)
    if len(sys.argv) > 1:
        row = cohort.loc[cohort["patient_id"] == sys.argv[1]].iloc[0]
    else:
        row = cohort.sort_values("risk_score", ascending=False).iloc[0]
    n = explain(row)
    print(f"Patient : {n.patient_id}")
    print(f"Source  : {n.source}" + (f"  ({n.note})" if n.note else ""))
    print()
    print(n.text)
