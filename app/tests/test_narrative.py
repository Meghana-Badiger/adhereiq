"""Offline tests for risk narratives (fake LLM, no API calls)."""
from types import SimpleNamespace

import pandas as pd

from ai.narrative import DISCLAIMER, check_narrative, explain, patient_facts
from ai.text_to_sql import DATA_PATH

ROW = pd.read_parquet(DATA_PATH).sort_values("risk_score", ascending=False).iloc[0]
FACTS = patient_facts(ROW)


def fake_client(text=None, error=None):
    def generate_content(model, contents, config):
        if error:
            raise error
        return SimpleNamespace(text=text)
    return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))


def test_facts_exclude_outcomes():
    joined = " ".join(FACTS).lower()
    assert "pdc" not in joined and "outcome" not in joined and "persistence" not in joined


def test_good_llm_text_is_used_with_disclaimer():
    text = (f"This patient is High risk with a score of {FACTS['risk score (probability of stopping within 1 year)']}. "
            "Low household income and HbA1c are associated with higher risk.")
    n = explain(ROW, client=fake_client(text), models=["fake"])
    assert n.source == "llm:fake" and n.text.endswith(DISCLAIMER)


def test_medical_advice_is_rejected():
    assert "medical-advice" in check_narrative("They should increase the dose to 1 mg.", FACTS)


def test_invented_number_is_rejected():
    assert "not in the facts" in check_narrative("Their cholesterol is 245.", FACTS)


def test_rejected_text_falls_back_to_template():
    n = explain(ROW, client=fake_client("Prescribe metformin."), models=["fake"])
    assert n.source == "template" and "rejected" in n.note and n.text.endswith(DISCLAIMER)


def test_quota_error_falls_back_to_template():
    class Quota(Exception):
        code = 429
    n = explain(ROW, client=fake_client(error=Quota()), models=["fake"])
    assert n.source == "template" and "QuotaExhausted" in n.note


def test_template_uses_only_facts():
    n = explain(ROW, client=fake_client(error=RuntimeError()), models=["fake"])
    body = n.text.replace(DISCLAIMER, "")
    assert check_narrative(body, FACTS) is None


def test_missing_hba1c_is_described_not_invented():
    cohort = pd.read_parquet(DATA_PATH)
    row = cohort[cohort["hba1c"].isna()].iloc[0]
    facts = patient_facts(row)
    assert facts["HbA1c (%)"] == "not recorded"
    n = explain(row, client=fake_client(error=RuntimeError()), models=["fake"])
    assert "nan" not in n.text.lower() and "None" not in n.text
