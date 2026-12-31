"""SQL guardrails for LLM-generated queries.

The LLM's SQL is untrusted. Before it runs, we parse it into a syntax tree
(sqlglot) and only allow a single, read-only SELECT on the `patients` table,
using real columns, with a capped row limit.
"""
from pathlib import Path

import sqlglot
import yaml
from sqlglot import exp
from sqlglot.errors import ParseError

DIALECT = "duckdb"
ALLOWED_TABLE = "patients"
MAX_ROWS = 500
DICTIONARY_PATH = Path(__file__).with_name("data_dictionary.yml")

# Node types that change data or the database. Never allowed anywhere in the tree.
FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Drop, exp.Create,
    exp.Alter, exp.Command, exp.Copy, exp.Pragma, exp.Set, exp.Use,
)

# DuckDB functions that can read files, the network or the environment.
FORBIDDEN_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "parquet_scan", "read_json",
    "read_json_auto", "read_ndjson", "read_text", "read_blob", "glob",
    "getenv", "current_setting", "query", "query_table", "sniff_csv",
}


class UnsafeSQLError(ValueError):
    """Raised when generated SQL breaks a guardrail rule."""


def load_allowed_columns(path: Path = DICTIONARY_PATH) -> set[str]:
    """Read the column names from the data dictionary."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {col["name"].lower() for col in data["columns"]}


def validate_sql(sql: str, allowed_columns: set[str], max_rows: int = MAX_ROWS) -> str:
    """Return a safe, limited version of `sql`, or raise UnsafeSQLError."""
    # Rule 1: it must parse, and be exactly one statement.
    try:
        statements = [s for s in sqlglot.parse(sql, read=DIALECT) if s is not None]
    except ParseError as e:
        raise UnsafeSQLError(f"SQL could not be parsed: {e}") from e
    if len(statements) != 1:
        raise UnsafeSQLError(f"Expected exactly 1 statement, got {len(statements)}.")
    tree = statements[0]

    # Rule 2: read-only SELECT, nothing that writes or changes settings.
    if not isinstance(tree, exp.Select):
        raise UnsafeSQLError(f"Only SELECT is allowed, got {tree.key.upper()}.")
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeSQLError(f"Forbidden operation: {node.key.upper()}.")
        if isinstance(node, exp.Func):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name in FORBIDDEN_FUNCTIONS:
                raise UnsafeSQLError(f"Forbidden function: {name}.")

    # Rule 3: only the `patients` table (CTE names defined in the query are fine).
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise UnsafeSQLError("Table functions / file paths are not allowed in FROM.")
        name = table.name.lower()
        if table.args.get("db") or table.args.get("catalog"):
            raise UnsafeSQLError(f"Qualified table names are not allowed: {table.sql()}.")
        if name != ALLOWED_TABLE and name not in cte_names:
            raise UnsafeSQLError(f"Unknown table: {name}. Only '{ALLOWED_TABLE}' is allowed.")

    # Rule 4: only real columns (or aliases created inside the query).
    aliases = {a.alias.lower() for a in tree.find_all(exp.Alias)}
    for cte in tree.find_all(exp.CTE):
        aliases |= {c.name.lower() for c in cte.args["alias"].columns}
    for column in tree.find_all(exp.Column):
        name = column.name.lower()
        if name and name not in allowed_columns and name not in aliases:
            raise UnsafeSQLError(f"Unknown column: {name}.")

    # Rule 5: force a row limit on the outer query.
    limit = tree.args.get("limit")
    current = None
    if limit is not None and isinstance(limit.expression, exp.Literal) and limit.expression.is_int:
        current = int(limit.expression.name)
    if current is None or current > max_rows:
        tree = tree.limit(max_rows)

    return tree.sql(dialect=DIALECT)
