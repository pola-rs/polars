"""
SQL queries with a nested query, and the rows that PostgreSQL returns for them.

The queries combine the FROM of the outer query, the FROM of the nested query, and
the way that the nested query reads both. A bare `v` is a column of the nested query
if that has one in SQL, and otherwise one of the outer query.

To update the snapshot after a change of the queries, run this from `py-polars`:

    python -m tests.unit.sql._subquery_corpus postgresql://user:password@host/db

Without a URI it only updates which queries are not supported.
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path
from typing import Any

import polars as pl

SNAPSHOT = Path(__file__).parent / "snapshots" / "subquery_corpus.json"

TABLES: dict[str, dict[str, list[int | None]]] = {
    "o": {"id": [1, 2, 3], "v": [3, 1, None]},
    "i": {"k": [1, 2, 2, 3], "v": [1, 2, None, -3]},
    "p": {"id": [1, 2, 3], "q": [2, 3, 1]},
}

OUTER = {
    "table": "o",
    "join": "o JOIN p USING (id)",
    "unnamed column": "(SELECT id, v, SUM(v) FROM o GROUP BY id, v) AS o",
}

INNER = {
    "table": "i",
    "name of outer relation": "i AS o",
    "renamed column": "(SELECT k, v AS w FROM i) AS i",
    "unnamed column": "(SELECT k, ABS(v) FROM i) AS i",
    "cte": "c",
    "aggregate": "(SELECT k, MAX(v) AS v, COUNT(*) FROM i GROUP BY k) AS i",
    "union": "(SELECT k, v FROM i UNION ALL SELECT id, v FROM o) AS i",
    "correlated": "(SELECT k, v, o.id AS id FROM i WHERE k <= o.id) AS i",
    "join": "i JOIN p ON p.id = i.k",
}

# fmt: off
QUERIES = {
    "where bare name": "SELECT id, (SELECT COUNT(*) FROM {inner} WHERE v > 1) AS r FROM {outer}",
    "where both": "SELECT id, (SELECT SUM(k) FROM {inner} WHERE k <= id) AS r FROM {outer}",
    "where qualified name": "SELECT id, (SELECT MAX(k) FROM {inner} WHERE k <> o.id) AS r FROM {outer}",
    "exists": "SELECT id, 0 AS r FROM {outer} WHERE EXISTS (SELECT 1 FROM {inner} WHERE k = v)",
    "not exists": "SELECT id, 0 AS r FROM {outer} WHERE NOT EXISTS (SELECT 1 FROM {inner} WHERE k = v AND k > 1)",
    "in": "SELECT id, 0 AS r FROM {outer} WHERE v IN (SELECT k FROM {inner})",
    "not in": "SELECT id, 0 AS r FROM {outer} WHERE id NOT IN (SELECT v FROM {inner} WHERE k = 2)",
    "projection": "SELECT id, (SELECT MAX(k + v) FROM {inner}) AS r FROM {outer}",
    "case": "SELECT id, (SELECT SUM(CASE WHEN v > 1 THEN k ELSE 0 END) FROM {inner}) AS r FROM {outer}",
    "group by": "SELECT id, (SELECT COUNT(*) FROM {inner} GROUP BY v ORDER BY 1 LIMIT 1) AS r FROM {outer}",
    "having": "SELECT id, (SELECT COUNT(*) FROM {inner} HAVING COUNT(*) > id) AS r FROM {outer}",
    "order by": "SELECT id, (SELECT k FROM {inner} ORDER BY v DESC, k LIMIT 1) AS r FROM {outer}",
    "order by both": "SELECT id, (SELECT k FROM {inner} ORDER BY k * v, k LIMIT 1) AS r FROM {outer}",
    "select alias": "SELECT id AS v, (SELECT COUNT(*) FROM {inner} WHERE v > 1) AS r FROM {outer}",
    "two levels": "SELECT id, (SELECT COUNT(*) FROM {inner} WHERE EXISTS (SELECT 1 FROM p WHERE p.id = k AND q > v)) AS r FROM {outer}",
    "set operation": "SELECT id, (SELECT SUM(u.k) FROM (SELECT k FROM {inner} WHERE v > 1 UNION ALL SELECT v FROM {inner}) AS u) AS r FROM {outer}",
    "lateral": "SELECT id, l.k AS r FROM {outer} CROSS JOIN LATERAL (SELECT k FROM {inner} WHERE v > 1) AS l",
    "lateral projection": "SELECT id, l.s AS r FROM {outer} CROSS JOIN LATERAL (SELECT k + v AS s FROM {inner}) AS l",
}
# fmt: on

Rows = list[list[int | None]]


def queries(inner: str) -> dict[str, str]:
    """The queries with this FROM of the nested query, by name."""
    found = {}
    for outer, use in product(OUTER, QUERIES):
        query = QUERIES[use].format(outer=OUTER[outer], inner=INNER[inner])
        if inner == "cte":
            query = f"WITH c AS (SELECT k, ABS(v) FROM i) {query}"
        found[f"{inner} / {outer} / {use}"] = query
    return found


def sorted_rows(df: pl.DataFrame) -> Rows:
    rows = [[None if v is None else int(v) for v in row] for row in df.rows()]
    return sorted(rows, key=lambda row: [(v is not None, v or 0) for v in row])


def polars_rows(query: str) -> Rows | None:
    """The rows that Polars returns, or `None` if it raises."""
    ctx = pl.SQLContext({name: pl.DataFrame(t) for name, t in TABLES.items()})
    try:
        return sorted_rows(ctx.execute(query, eager=True))
    except pl.exceptions.PolarsError:
        return None


def postgres_rows(query: str, uri: str) -> Rows | None:
    """The rows that PostgreSQL returns, or `None` if the query is not valid."""
    tables = []
    for name, columns in TABLES.items():
        rows = zip(*columns.values(), strict=True)
        values = ", ".join(
            f"({', '.join('NULL' if v is None else str(v) for v in row)})"
            for row in rows
        )
        tables.append(f"{name}({', '.join(columns)}) AS (VALUES {values})")
    prefix = f"WITH {', '.join(tables)}"
    query = query.replace("WITH", f"{prefix},", 1) if "WITH" in query else query
    query = query if query.startswith(prefix) else f"{prefix} {query}"
    try:
        return sorted_rows(pl.read_database_uri(query, uri))
    except RuntimeError as exc:
        if "db error" not in str(exc):
            raise
        return None


def main(uri: str | None) -> None:
    all_queries = {k: q for inner in INNER for k, q in queries(inner).items()}
    if uri is None:
        rows = json.loads(SNAPSHOT.read_text())["rows"]
    else:
        rows = {name: postgres_rows(query, uri) for name, query in all_queries.items()}
    unsupported = [
        name
        for name, query in all_queries.items()
        if rows[name] is not None and polars_rows(query) is None
    ]

    def lines(items: list[str]) -> str:
        return ",\n".join(f"    {item}" for item in items)

    row_lines = [f"{json.dumps(name)}: {json.dumps(r)}" for name, r in rows.items()]
    SNAPSHOT.write_text(
        f'{{\n  "rows": {{\n{lines(row_lines)}\n  }},\n'
        f'  "unsupported": [\n{lines([json.dumps(name) for name in unsupported])}\n  ]\n}}\n'
    )


def snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = json.loads(SNAPSHOT.read_text())
    return snapshot


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
