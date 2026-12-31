"""Offline tests for the evaluation scorer (no API calls)."""

import pandas as pd
import yaml

from ai.evaluate import GOLD_PATH, results_match
from ai.text_to_sql import connect


def test_same_value_different_column_name():
    assert results_match(pd.DataFrame({"n": [9]}), pd.DataFrame({"count_star()": [9]}))


def test_rounding_difference_is_tolerated():
    assert results_match(pd.DataFrame({"pct": [54.5]}), pd.DataFrame({"x": [54.468]}))


def test_fraction_vs_percent_is_wrong():
    assert not results_match(pd.DataFrame({"pct": [54.5]}), pd.DataFrame({"x": [0.545]}))


def test_row_order_ignored_and_extra_columns_allowed():
    gold = pd.DataFrame({"tier": ["High", "Low"], "n": [2, 5]})
    ai = pd.DataFrame({"tier": ["Low", "High"], "n": [5, 2], "avg": [0.1, 0.2]})
    assert results_match(gold, ai)


def test_wrong_number_fails():
    assert not results_match(pd.DataFrame({"n": [9]}), pd.DataFrame({"n": [15]}))


def test_all_gold_sql_runs():
    con = connect()
    items = yaml.safe_load(GOLD_PATH.read_text(encoding="utf-8"))["questions"]
    assert len(items) >= 20
    for item in items:
        if item["gold_sql"]:
            assert len(con.execute(item["gold_sql"]).df()) > 0, item["id"]
