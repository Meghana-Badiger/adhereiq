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
import time
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from ai.llm import QuotaExhausted, generate, make_client, model_chain  # noqa: F401
from ai.sql_guard import DICTIONARY_PATH, UnsafeSQLError, load_allowed_columns, validate_sql

APP_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = APP_DIR / "data" / "patient_cohort.parquet"
TOP_K = 8            # how many column descriptions to send to the LLM
MAX_ATTEMPTS = 2     # first try + one self-correction
EMBED_DIM = 768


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


@dataclass
class SQLResult:
    question: str
    sql: str | None = None
    data: pd.DataFrame | None = None
    error: str | None = None
    columns_used: list[str] = field(default_factory=list)
    attempts: int = 0
    model: str | None = None
    trace: list[dict] = field(default_factory=list)       # step-by-step log for the UI ("show your work")
    retrieval: list[dict] = field(default_factory=list)   # columns found + how (keyword / meaning score)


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
        self.client = client or make_client()
        self.models = model_chain(model)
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
        return [r["column"] for r in self.retrieve_scored(question, k)]

    def retrieve_scored(self, question: str, k: int = TOP_K) -> list[dict]:
        """Same as retrieve(), but also says HOW each column was found and its cosine similarity."""
        q = self._embed([question], "RETRIEVAL_QUERY")[0]
        scores = dict(zip(self.names, (self.doc_vectors @ q).tolist()))
        keyword = self.keyword_matches(question)
        chosen = [{"column": c, "how": "keyword", "score": scores[c]} for c in keyword]
        for name in sorted(scores, key=scores.get, reverse=True):
            if len(chosen) >= k:
                break
            if name not in keyword:
                chosen.append({"column": name, "how": "meaning", "score": scores[name]})
        return chosen

    # ---------- generation ----------
    def _generate(self, prompt: str) -> str:
        """Rules go inside the prompt (works for Gemini and Gemma); falls back across models."""
        text, self.model = generate(self.client, self.models, f"{SYSTEM_PROMPT}\n\n{prompt}")
        return text

    def _prompt(self, question: str, columns: list[str], feedback: str | None) -> str:
        lines = "\n".join(f"- {self.docs[c]}" for c in columns)
        prompt = f"Table `patients`: {self.table_description}\nColumns:\n{lines}\n\nQuestion: {question}\nSQL:"
        if feedback:
            prompt += f"\n\n{feedback}\nWrite a corrected query."
        return prompt

    # ---------- main entry ----------
    def ask(self, question: str, on_step=None) -> SQLResult:
        """Answer a question. on_step(name, detail) is called live after each stage (for the UI)."""
        result = SQLResult(question=question)

        def log(step: str, detail: str, started: float, ok: bool = True) -> None:
            entry = {"step": step, "detail": detail, "ms": round(1000 * (time.time() - started)), "ok": ok}
            result.trace.append(entry)
            if on_step:
                on_step(entry)

        t = time.time()
        result.retrieval = self.retrieve_scored(question)
        result.columns_used = [r["column"] for r in result.retrieval]
        n_kw = sum(r["how"] == "keyword" for r in result.retrieval)
        log("retrieve", f"{len(result.columns_used)} relevant columns ({n_kw} by keyword, "
                        f"{len(result.columns_used) - n_kw} by meaning)", t)
        feedback = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            result.attempts = attempt
            t = time.time()
            raw = clean_sql(self._generate(self._prompt(question, result.columns_used, feedback)))
            log("generate", f"{self.model} wrote the SQL" + (" (self-correction)" if attempt > 1 else ""), t)
            if raw.upper() == "CANNOT_ANSWER":
                result.error = "This question can't be answered from the cohort data."
                log("guard", "the model said the data can't answer this, so nothing was run", time.time(), ok=False)
                return result
            t = time.time()
            try:
                result.sql = validate_sql(raw, self.allowed_columns)
                log("guard", "passed: read-only · single statement · allowed table · real columns · row limit", t)
                t = time.time()
                result.data = self.con.cursor().execute(result.sql).df()   # cursor = thread-safe (web app)
                log("run", f"{len(result.data):,} row(s) from a locked, read-only DuckDB", t)
                result.error = None
                result.model = self.model
                return result
            except (UnsafeSQLError, duckdb.Error) as e:
                # Self-correction: show the model its SQL and the error, then try again.
                log("guard" if isinstance(e, UnsafeSQLError) else "run", f"rejected: {e}", t, ok=False)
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
