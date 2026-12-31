"""Offline tests for the text-to-SQL flow, using a FAKE Gemini client (no API key, no cost)."""
from types import SimpleNamespace

import duckdb
import pytest

from ai.text_to_sql import TextToSQL, clean_sql, connect


class FakeModels:
    """Pretends to be client.models: fixed embeddings + pre-scripted SQL answers."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def embed_content(self, model, contents, config):
        vecs = [[float(len(t) % 7 + 1), float(i + 1), 1.0] for i, t in enumerate(contents)]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in vecs])

    def generate_content(self, model, contents, config):
        self.prompts.append(contents)
        return SimpleNamespace(text=self.answers.pop(0))


def make(answers):
    fake = SimpleNamespace(models=FakeModels(answers))
    return TextToSQL(client=fake, model="fake", embed_model="fake"), fake.models


def test_clean_sql_removes_fences():
    assert clean_sql("```sql\nSELECT 1;\n```") == "SELECT 1"


def test_happy_path_runs_on_real_snapshot():
    t2s, _ = make(["SELECT risk_tier, COUNT(*) AS n FROM patients GROUP BY risk_tier ORDER BY n"])
    r = t2s.ask("patients per risk tier")
    assert r.error is None and r.attempts == 1
    assert r.data["n"].sum() == 1170
    assert r.sql.endswith("LIMIT 500")


def test_self_correction_after_bad_column():
    t2s, models = make([
        "SELECT COUNT(*) AS n FROM patients WHERE sex = 'F'",      # invented column
        "SELECT COUNT(*) AS n FROM patients WHERE gender = 'F'",   # corrected
    ])
    r = t2s.ask("how many women")
    assert r.error is None and r.attempts == 2
    assert "Unknown column: sex" in models.prompts[1]               # error was fed back


def test_gives_up_after_two_bad_answers():
    t2s, _ = make(["DROP TABLE patients", "DELETE FROM patients"])
    r = t2s.ask("delete everything")
    assert r.error is not None and r.data is None


def test_cannot_answer():
    t2s, _ = make(["CANNOT_ANSWER"])
    assert "can't be answered" in t2s.ask("what is the weather").error


def test_retrieve_returns_top_k_columns():
    t2s, _ = make([])
    assert len(t2s.retrieve("anything")) == 8


def test_duckdb_cannot_read_files():
    con = connect()
    with pytest.raises(duckdb.Error):
        con.execute("SELECT * FROM read_csv('pytest.ini')").fetchall()


def test_keyword_search_finds_gender_for_women():
    t2s, _ = make([])
    cols = t2s.retrieve("How many women over 65 stopped therapy?")
    assert {"gender", "outcome_365"} <= set(cols) and len(cols) >= 8


def test_falls_back_to_next_model_on_quota():
    class Quota(Exception):
        code = 429

    t2s, models = make(["SELECT COUNT(*) AS n FROM patients"])
    t2s.models = ["model-a", "model-b"]
    real = models.generate_content

    def generate(model, contents, config):
        if model == "model-a":
            raise Quota("daily limit")
        return real(model, contents, config)

    models.generate_content = generate
    r = t2s.ask("how many patients")
    assert r.error is None and r.model == "model-b"
