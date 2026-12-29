from __future__ import annotations

import pytest

from tests.unit.sql._subquery_corpus import INNER, polars_rows, queries, snapshot


@pytest.mark.parametrize("inner", INNER)
def test_subquery_corpus(inner: str) -> None:
    expected = snapshot()
    wrong = {}
    unsupported = []
    for name, query in queries(inner).items():
        rows = polars_rows(query)
        expected_rows = expected["rows"][name]
        if rows is None:
            if expected_rows is not None:
                unsupported.append(name)
        elif rows != expected_rows:
            wrong[query] = {"polars": rows, "postgres": expected_rows}
    assert wrong == {}
    # If more queries are supported, update the snapshot (see `_subquery_corpus.py`).
    assert unsupported == [
        name for name in expected["unsupported"] if name.startswith(f"{inner} / ")
    ]
