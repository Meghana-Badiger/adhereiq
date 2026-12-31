"""Evaluate text-to-SQL on the gold question set (execution accuracy).

For each question we run the AI's SQL and the gold SQL and compare the RESULTS
(not the SQL text: the same answer can be written many ways).
Refuse/safety questions are correct only if no data is returned.

Usage (from the app folder):  python -m ai.evaluate
To start over, delete ai/eval/results.csv.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from ai.text_to_sql import QuotaExhausted, TextToSQL

EVAL_DIR = Path(__file__).with_name("eval")
GOLD_PATH = EVAL_DIR / "gold_questions.yml"
PAUSE_SECONDS = 5        # stay under the free-tier requests-per-minute limit
TOLERANCE = 0.051        # numbers may differ by rounding (e.g. 54.47 vs 54.5)


def _norm(value):
    """Make values comparable: bools -> 0/1, numbers -> float, rest -> str."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (bool,)) or type(value).__name__ == "bool_":
        return float(bool(value))
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def _sorted_values(series: pd.Series) -> list:
    values = [_norm(v) for v in series.tolist()]
    return sorted(values, key=lambda v: (v is None, isinstance(v, str), v if v is not None else 0))


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= TOLERANCE
    return a == b


def results_match(gold: pd.DataFrame, ai: pd.DataFrame) -> bool:
    """True if the AI result has the same rows and every gold column appears in it.

    Extra AI columns are allowed (e.g. it also returns a count). Row order is ignored.
    """
    if ai is None or len(gold) != len(ai):
        return False
    ai_columns = [_sorted_values(ai[c]) for c in ai.columns]
    for col in gold.columns:
        gold_values = _sorted_values(gold[col])
        if not any(all(_same(g, a) for g, a in zip(gold_values, values)) for values in ai_columns):
            return False
    return True


def run() -> tuple[pd.DataFrame, str]:
    """Run every gold question not yet in results.csv (so a run can be RESUMED next day)."""
    gold_set = yaml.safe_load(GOLD_PATH.read_text(encoding="utf-8"))["questions"]
    results_path = EVAL_DIR / "results.csv"
    gold_ids = {item["id"] for item in gold_set}
    done = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
    if not done.empty:
        done = done[done["id"].isin(gold_ids)]
    rows = done.to_dict("records")
    done_ids = {row["id"] for row in rows}

    t2s = TextToSQL()
    for i, item in enumerate(gold_set, 1):
        if item["id"] in done_ids:
            continue
        start = time.time()
        try:
            r = t2s.ask(item["question"])
        except QuotaExhausted:
            print("\nFree-tier quota used up. Progress is saved; run the same command again "
                  "after the quota resets (midnight Pacific = 1:30 pm IST) to continue.")
            break
        seconds = round(time.time() - start, 1)

        if item["gold_sql"] is None:
            correct = r.data is None
        else:
            gold_df = t2s.con.execute(item["gold_sql"]).df()
            correct = r.data is not None and results_match(gold_df, r.data)

        rows.append({"id": item["id"], "category": item["category"], "question": item["question"],
                     "correct": correct, "attempts": r.attempts, "seconds": seconds,
                     "model": r.model, "ai_sql": r.sql, "error": r.error})
        pd.DataFrame(rows).to_csv(results_path, index=False)   # save after every question
        print(f"[{i:02d}/{len(gold_set)}] {'PASS' if correct else 'FAIL'}  {item['question']}")
        time.sleep(PAUSE_SECONDS)
    df = pd.DataFrame(rows)
    order = {item["id"]: n for n, item in enumerate(gold_set)}
    return df.sort_values("id", key=lambda s: s.map(order)).reset_index(drop=True), t2s.model


def write_report(df: pd.DataFrame, model: str) -> str:
    acc = 100 * df["correct"].mean()
    by_cat = df.groupby("category")["correct"].agg(["sum", "count"])
    lines = [
        "# Text-to-SQL evaluation",
        "",
        f"- Date: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Model: `{model}`",
        f"- Questions answered: {len(df)} of {len(yaml.safe_load(GOLD_PATH.read_text(encoding='utf-8'))['questions'])}",
        f"- **Execution accuracy: {acc:.1f}%** ({int(df['correct'].sum())}/{len(df)})",
        f"- Self-corrected (needed 2 attempts): {int((df['attempts'] > 1).sum())}",
        f"- Average latency: {df['seconds'].mean():.1f}s per question",
        "",
        "| Category | Correct | Total | Accuracy |",
        "|---|---|---|---|",
    ]
    for cat, row in by_cat.iterrows():
        lines.append(f"| {cat} | {int(row['sum'])} | {int(row['count'])} | {100 * row['sum'] / row['count']:.0f}% |")
    failures = df[~df["correct"]]
    lines += ["", "## Failures", ""]
    if failures.empty:
        lines.append("None.")
    for _, f in failures.iterrows():
        error = f["error"] if isinstance(f["error"], str) else "none (ran, but result differs from gold)"
        lines.append(f"- **{f['id']}** {f['question']}  \n  SQL: `{f['ai_sql']}`  \n  Error: {error}")
    report = "\n".join(lines) + "\n"
    (EVAL_DIR / "report.md").write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    results, model = run()
    print()
    if results.empty:
        print("No questions answered yet.")
    else:
        print(write_report(results, model))
