"""Unit tests for the SQL guardrails. Run from the repo root: python -m pytest"""
import duckdb
import pandas as pd
import pytest

from ai.sql_guard import UnsafeSQLError, load_allowed_columns, validate_sql

COLUMNS = load_allowed_columns()


def guard(sql: str) -> str:
    return validate_sql(sql, COLUMNS)


# ---------- queries that must PASS ----------

def test_dictionary_has_21_columns():
    assert len(COLUMNS) == 21


def test_simple_select_gets_limit():
    out = guard("SELECT patient_id, age FROM patients WHERE age >= 65")
    assert out.endswith("LIMIT 500")


def test_small_limit_is_kept():
    assert guard("SELECT * FROM patients LIMIT 10").endswith("LIMIT 10")


def test_large_limit_is_capped():
    assert guard("SELECT * FROM patients LIMIT 100000").endswith("LIMIT 500")


def test_aggregate_with_alias_in_order_by():
    sql = """SELECT risk_tier, COUNT(*) AS n, AVG(pdc) AS avg_pdc
             FROM patients GROUP BY risk_tier ORDER BY n DESC"""
    assert "GROUP BY" in guard(sql)


def test_cte_is_allowed():
    sql = """WITH high AS (SELECT * FROM patients WHERE risk_tier = 'High')
             SELECT gender, COUNT(*) AS n FROM high GROUP BY gender"""
    guard(sql)


def test_guarded_sql_runs_on_duckdb():
    patients = pd.DataFrame({c: [None] for c in COLUMNS})  # 1-row empty table, real columns
    patients = patients.astype("float64")
    out = guard("SELECT COUNT(*) AS n FROM patients WHERE age >= 65")
    duckdb.query(out).fetchall()  # must execute without error


# ---------- queries that must be BLOCKED ----------

@pytest.mark.parametrize("sql", [
    "DELETE FROM patients",
    "DROP TABLE patients",
    "UPDATE patients SET age = 1",
    "INSERT INTO patients (age) VALUES (1)",
    "CREATE TABLE x AS SELECT * FROM patients",
])
def test_writes_are_blocked(sql):
    with pytest.raises(UnsafeSQLError):
        guard(sql)


def test_multiple_statements_blocked():
    with pytest.raises(UnsafeSQLError, match="1 statement"):
        guard("SELECT * FROM patients; DROP TABLE patients")


def test_unknown_table_blocked():
    with pytest.raises(UnsafeSQLError, match="Unknown table"):
        guard("SELECT * FROM doctors")


def test_qualified_table_blocked():
    with pytest.raises(UnsafeSQLError):
        guard("SELECT * FROM adhereiq.gold.patients")


def test_unknown_column_blocked():
    with pytest.raises(UnsafeSQLError, match="Unknown column"):
        guard("SELECT diagnosis_name FROM patients")


@pytest.mark.parametrize("sql", [
    "SELECT * FROM read_csv('C:/secrets.csv')",
    "SELECT * FROM 'C:/secrets.csv'",
    "SELECT getenv('GEMINI_API_KEY') FROM patients",
    "SELECT * FROM patients WHERE patient_id IN (SELECT * FROM read_parquet('x.parquet'))",
])
def test_file_and_env_access_blocked(sql):
    with pytest.raises(UnsafeSQLError):
        guard(sql)


def test_garbage_is_blocked():
    with pytest.raises(UnsafeSQLError):
        guard("SELEC age FROM")
