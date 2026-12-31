"""Text-to-SQL with RAG.

Question (plain English)
  -> embed question (Gemini embeddings)
  -> retrieve the most relevant column descriptions (cosine similarity)   <- RAG
  -> ask Gemini for ONE DuckDB SELECT, grounded on those columns
  -> validate with the SQL guardrails (retry once with the error if rejected)
  -> run on the Parquet snapshot in a locked-down DuckDB.

Usage (from the app folder):  python -m ai.text_to_sql "How many women stopped therapy?"
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

from ai.sql_guard import DICTIONARY_PATH, UnsafeSQLError, load_allowed_columns, validate_sql

APP_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = APP_DIR / "data" / "patient_cohort.parquet"
TOP_K = 8            # how many column descriptions to send to the LLM
MAX_ATTEMPTS = 2     # first try + one self-correction
EMBED_DIM = 768

load_dotenv(APP_DIR.parent / ".env")

SYSTEM_PROMPT = """You translate questions about a SYNTHETIC patient cohort into ONE DuckDB SQL query.
Rules:
- Use only the table `patients` and only the columns listed in the prompt.
- Return a single SELECT statement only: no explanation, no comments, no markdown.
- Use the exact allowed values shown (for example gender 'F'/'M', risk_tier 'High').
- Use the 'also called' hints to map the user's words to columns and values.
- "over N" / "more than N" / "above N" means > N; "at least N" means >= N; "under N" means < N.
- For percentages use ROUND(100.0 * <part> / <total>, 1) and give every computed column a short alias.
- If the question cannot be answered with these columns, return exactly: CANNOT_ANSWER

Examples:
Question: How many men over 70 are on insulin?
SQL: SELECT COUNT(*) AS patients FROM patients WHERE gender = 'M' AND age > 70 AND on_insulin = 1

Question: What percentage of patients aged at least 65 discontinued?
SQL: SELECT ROUND(100.0 * COUNT(*) FILTER (WHERE outcome_365 = 'discontinued') / COUNT(*), 1) AS pct_discontinued FROM patients WHERE age >= 65

Question: Average PDC by risk tier
SQL: SELECT risk_tier, ROUND(AVG(pdc), 3) AS avg_pdc, COUNT(*) AS patients FROM patients GROUP BY risk_tier ORDER BY avg_pdc"""


class QuotaExhausted(RuntimeError):
    """Every configured model returned 429 (quota) or 404 (unknown model)."""


@dataclass
class SQLResult:
    question: str
    sql: str | None = None
    data: pd.DataFrame | None = None
    error: str | None = None
    columns_used: list[str] = field(default_factory=list)
    attempts: int = 0
    model: str | None = None


def load_keywords(path: Path = DICTIONARY_PATH) -> dict[str, set[str]]:
    """Exact words per column (its name + the word part of each synonym) for keyword search."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    keywords = {}
    for col in data["columns"]:
        words = {col["name"].replace("_", " ").lower()}
        for syn in col.get("synonyms", []):
            words.add(re.split(r"\s*[=(]", str(syn))[0].strip().lower())
        keywords[col["name"]] = {w for w in words if w}
    return keywords


def load_column_docs(path: Path = DICTIONARY_PATH) -> tuple[str, dict[str, str]]:
    """Turn each column of the data dictionary into one short text 'document'."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    docs = {}
    for col in data["columns"]:
        text = f"{col['name']} ({col['type']}): {col['description']}"
        if col.get("values"):
            text += f" Allowed values: {col['values']}."
        if col.get("synonyms"):
            text += f" Also called: {'; '.join(map(str, col['synonyms']))}."
        docs[col["name"]] = text
    return data["description"].strip(), docs


def clean_sql(text: str) -> str:
    """Remove markdown fences / trailing semicolons the LLM sometimes adds."""
    text = re.sub(r"^```(?:sql)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    return text.strip().rstrip(";").strip()


def connect(path: Path = DATA_PATH) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with the cohort loaded, then file/network access switched off."""
    con = duckdb.connect()
    con.execute(f"CREATE TABLE patients AS SELECT * FROM read_parquet('{path.as_posix()}')")
    con.execute("SET enable_external_access = false")   # defence in depth: no files, no URLs
    con.execute("SET lock_configuration = true")         # the query cannot turn it back on
    return con


class TextToSQL:
    def __init__(self, client=None, model: str | None = None, embed_model: str | None = None,
                 con: duckdb.DuckDBPyConnection | None = None):
        if client is None:
            from google import genai
            from google.genai import types
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is missing. Put it in the .env file at the repo root.")
            # v1beta: the API version that supports system instructions.
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta"))
        self.client = client
        # One or more models, comma-separated. Each free-tier model has its OWN daily quota,
        # so when one is used up (HTTP 429) we fall back to the next.
        self.models = [m.strip() for m in (model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")).split(",") if m.strip()]
        self.model = self.models[0]
        self.embed_model = embed_model or os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
        self.con = con or connect()
        self.allowed_columns = load_allowed_columns()
        self.table_description, self.docs = load_column_docs()
        self.names = list(self.docs)
        self.keywords = load_keywords()
        # Embed all column descriptions once (one API call), reuse for every question.
        self.doc_vectors = self._embed(list(self.docs.values()), "RETRIEVAL_DOCUMENT")

    # ---------- RAG ----------
    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types
        resp = self.client.models.embed_content(
            model=self.embed_model,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM),
        )
        vectors = np.array([e.values for e in resp.embeddings], dtype="float32")
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)  # unit length -> dot = cosine

    def keyword_matches(self, question: str) -> list[str]:
        """Columns whose name or synonym appears as a whole word in the question."""
        q = question.lower()
        return [name for name, words in self.keywords.items()
                if any(re.search(rf"\b{re.escape(w)}\b", q) for w in words)]

    def retrieve(self, question: str, k: int = TOP_K) -> list[str]:
        """Hybrid search: keyword hits first, then the closest columns by meaning (cosine), up to k."""
        q = self._embed([question], "RETRIEVAL_QUERY")[0]
        scores = self.doc_vectors @ q
        by_meaning = [self.names[i] for i in np.argsort(-scores)]
        chosen = self.keyword_matches(question)
        for name in by_meaning:
            if len(chosen) >= k:
                break
            if name not in chosen:
                chosen.append(name)
        return chosen

    # ---------- generation ----------
    def _generate(self, prompt: str) -> str:
        """Call the LLM. Rules go inside the prompt, so any model (Gemini or Gemma) works.
        On quota exhausted (429) or unknown model (404), try the next model in the list."""
        from google.genai import types
        last_error = None
        for model in self.models:
            try:
                resp = self.client.models.generate_content(
                    model=model,
                    contents=f"{SYSTEM_PROMPT}\n\n{prompt}",
                    config=types.GenerateContentConfig(temperature=0),
                )
                self.model = model
                return resp.text or ""
            except Exception as e:
                if getattr(e, "code", None) not in (404, 429):
                    raise
                last_error = e
        raise QuotaExhausted(f"All models unavailable or out of quota: {self.models}") from last_error

    def _prompt(self, question: str, columns: list[str], feedback: str | None) -> str:
        lines = "\n".join(f"- {self.docs[c]}" for c in columns)
        prompt = f"Table `patients`: {self.table_description}\nColumns:\n{lines}\n\nQuestion: {question}\nSQL:"
        if feedback:
            prompt += f"\n\n{feedback}\nWrite a corrected query."
        return prompt

    # ---------- main entry ----------
    def ask(self, question: str) -> SQLResult:
        result = SQLResult(question=question)
        result.columns_used = self.retrieve(question)
        feedback = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            result.attempts = attempt
            raw = clean_sql(self._generate(self._prompt(question, result.columns_used, feedback)))
            if raw.upper() == "CANNOT_ANSWER":
                result.error = "This question can't be answered from the cohort data."
                return result
            try:
                result.sql = validate_sql(raw, self.allowed_columns)
                result.data = self.con.execute(result.sql).df()
                result.error = None
                result.model = self.model
                return result
            except (UnsafeSQLError, duckdb.Error) as e:
                # Self-correction: show the model its SQL and the error, then try again.
                result.sql, result.error = raw, str(e)
                feedback = f"Your previous SQL was rejected.\nSQL: {raw}\nError: {e}"
        return result


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How many patients are in each risk tier?"
    r = TextToSQL().ask(question)
    print(f"Question : {r.question}")
    print(f"Columns  : {', '.join(r.columns_used)}")
    print(f"Attempts : {r.attempts}")
    print(f"Model    : {r.model}")
    print(f"SQL      : {r.sql}")
    print(r.data.to_string(index=False) if r.error is None else f"ERROR    : {r.error}")
