from __future__ import annotations

from typing import TYPE_CHECKING

from polars._plr import PyLazyFrame
from polars._utils.wrap import wrap_ldf

if TYPE_CHECKING:
    from pyspark.sql.connect.dataframe import DataFrame

    from polars import LazyFrame


def from_pyspark(df: DataFrame) -> LazyFrame:
    """Translate a trusted Spark Connect DataFrame without collecting its rows."""
    from pyspark.sql.connect import proto
    from pyspark.sql.connect.dataframe import DataFrame

    if not isinstance(df, DataFrame):
        msg = "expected a Spark Connect DataFrame, not a classic PySpark DataFrame"
        raise TypeError(msg)
    if not hasattr(PyLazyFrame, "from_spark_plan"):
        msg = "rebuild Polars with the polars-python/spark feature"
        raise RuntimeError(msg)

    # `to_proto` can query server-side compression settings even for local plans.
    relation = df._plan.plan(df.sparkSession.client)
    plan = proto.Plan(root=relation)
    return wrap_ldf(PyLazyFrame.from_spark_plan(plan.SerializeToString()))
