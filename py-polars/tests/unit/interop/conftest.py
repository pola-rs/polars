from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from polars._plr import PyLazyFrame

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pyspark.sql.connect.session import SparkSession


@pytest.fixture
def spark() -> Iterator[SparkSession]:
    if not hasattr(PyLazyFrame, "from_spark_plan"):
        pytest.skip("requires polars-python/spark")
    pytest.importorskip("pyspark.sql.connect.session")
    from pyspark.sql.connect.session import SparkSession

    # There is deliberately no Spark server or JVM in these tests.
    session = SparkSession("sc://127.0.0.1:0")
    try:
        yield session
    finally:
        session.client.close()
