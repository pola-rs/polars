"""Adapt Apache Spark's PlanGenerationTestSuite fixtures for differential execution."""

import hashlib
import tarfile
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql.connect import proto

from . import SPARK_REVISION

# Hash the fixture names and contents, not GitHub's tar and compression metadata.
QUERIES_SHA256 = "d76fc6afa85b18a0809c275531baa7397d4cd20a5300a0a8374488aa2d5a84a7"


def queries(archive):
    prefix = f"spark-{SPARK_REVISION}/sql/connect/common/src/test/resources/query-tests/queries/"
    source = (
        archive.open("rb")
        if archive
        else urlopen(
            f"https://codeload.github.com/apache/spark/tar.gz/{SPARK_REVISION}",
            timeout=90,
        )
    )
    files = {}
    with source, tarfile.open(fileobj=source, mode="r|gz") as tar:
        for member in tar:
            if (
                member.isfile()
                and member.name.startswith(prefix)
                and member.name.endswith(".proto.bin")
            ):
                name = member.name.removeprefix(prefix)
                files[name] = tar.extractfile(member).read()

    digest = hashlib.sha256()
    for name, data in sorted(files.items()):
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    if digest.hexdigest() != QUERIES_SHA256:
        raise ValueError(
            "unexpected Spark Connect fixture set; check the pinned Spark revision"
        )
    for name, data in sorted(files.items()):
        yield name.removesuffix(".proto.bin"), proto.Relation.FromString(data)


def write_inputs():
    """Provide nonempty tables with the exact field names and types of the local inputs."""
    ids = pa.array([10, 10, 2, 3, 3, 4, None], pa.int64())
    a = pa.array([-5, 0, 1, None, 12, 21, 3], pa.int32())
    b = pa.array([0.5, 2.0, -1.5, 0.0, None, 0.25, float("nan")], pa.float64())
    basic = {"id": ids, "a": a, "b": b}
    d = pa.StructArray.from_arrays(list(basic.values()), names=list(basic))
    dates = pa.array([0, -1, 18321, 19000, None, 20000, 20200], pa.date32())
    t = pa.array(
        [0, -1, 1234567, 86400000000, None, 1609459200000000, 1000000],
        pa.timestamp("us", tz="UTC"),
    )
    tables = {
        "basic": basic,
        "nested": {
            **basic,
            "d": d,
            "e": pa.array(
                [[1, 2, 1], [], [None, 1], None, [-2], [3, None], [0]],
                pa.list_(pa.int32()),
            ),
            "f": pa.array(
                [{"bob": value} for value in d.to_pylist()],
                pa.map_(pa.string(), d.type),
            ),
            "g": ["  Spark ", "", "é中", None, "jar.jar", "Ab", "42"],
        },
        "flags": {"id": ids, "flag": [True, False, None, False, True, None, True]},
        "binary": {
            "id": ids,
            "bytes": [b"", b"ab", None, b"\x00", b"\xff", b"xyz", b"123456"],
        },
        "dates": {
            "d": dates,
            "t": t,
            "s": [
                "1970-01-01",
                "1969-12-31",
                "2020-02-29",
                "2022-01-01",
                None,
                "2024-06-01",
                "2025-01-01",
            ],
            "x": ids,
            "wt": pa.StructArray.from_arrays([t, t], names=["start", "end"]),
        },
    }
    for name, fields in tables.items():
        pq.write_table(pa.table(fields), Path(f"{name}.parquet"))


SCHEMAS = {
    "struct<id:bigint,a:int,b:double>": "basic",
    "struct<id:bigint,a:int,b:double,d:struct<id:bigint,a:int,b:double>,"
    "e:array<int>,f:map<string,struct<id:bigint,a:int,b:double>>,g:string>": "nested",
    "struct<id:bigint,flag:boolean>": "flags",
    "struct<id:bigint,bytes:binary>": "binary",
    "struct<d:date,t:timestamp,s:string,x:bigint,wt:struct<start:timestamp,end:timestamp>>": "dates",
}

# Opt into deterministic operations, not arbitrary Spark plans (SQL, UDFs, JDBC,
# external files, session state, random and clock functions, etc.).
FAMILIES = {
    "math": """
        + - * / % & | ^ ~ abs acos acosh asin asinh atan atan2 atanh bin bit_count bit_get
        ceil ceiling conv cos cosh cot csc degrees e exp expm1 factorial floor getbit
        hypot ln log log10 log1p log2 negate negative pi pmod positive power radians
        rint round sec shiftleft shiftright shiftrightunsigned sign signum sin sinh sqrt
        tan tanh try_add try_divide try_multiply try_subtract width_bucket
    """,
    "predicates": """
        and or ! not <=> = >= > <= < in isNaN isNotNull isNull isnotnull isnull
        coalesce equal_null greatest ifnull least nanvl nullif nvl nvl2 when
    """,
    "strings": """
        ascii bit_length btrim char char_length character_length chr concat concat_ws
        contains endswith find_in_set format_number ilike initcap lcase left len length
        levenshtein like locate lower lpad ltrim octet_length overlay position regexp
        regexp_count regexp_extract regexp_extract_all regexp_instr regexp_like regexp_replace
        regexp_substr replace reverse right rlike rpad rtrim split split_part startswith
        substr substring substring_index translate trim ucase upper
    """,
    "binary": "base64 crc32 decode encode hash hex md5 sha sha1 sha2 unhex xxhash64",
    "arrays": """
        array array_append array_compact array_contains array_distinct array_except
        array_insert array_intersect array_join array_max array_min array_position
        array_prepend array_remove array_repeat array_size array_sort array_union
        arrays_overlap arrays_zip cardinality element_at flatten get size slice sort_array
        try_element_at
    """,
    "temporal": """
        add_months convert_timezone date_add date_diff date_format date_from_unix_date
        date_part date_sub date_trunc dateadd datediff datepart day dayname dayofmonth
        dayofweek dayofyear extract from_unixtime from_utc_timestamp hour last_day
        make_date minute month monthname months_between next_day quarter second
        timestamp_micros timestamp_millis timestamp_seconds timestampadd timestampdiff
        to_date to_timestamp to_utc_timestamp trunc try_to_date unix_date unix_micros
        unix_millis unix_seconds weekday weekofyear year
    """,
    "aggregate": """
        any approx_count_distinct avg bit_and bit_or bit_xor bool_and bool_or corr
        count count_if covar_pop covar_samp every kurtosis max median min product
        skewness some std stddev stddev_pop stddev_samp sum try_avg try_sum var_pop
        var_samp variance
    """,
}
FUNCTIONS = {op: family for family, ops in FAMILIES.items() for op in ops.split()}


def normalize(root):
    """Return family, operation and exclusion reason, adapting only input and output names."""
    kind = root.WhichOneof("rel_type")
    node = getattr(root, kind)
    family, op = "relations", kind
    if kind == "range":
        return family, op, None
    if kind == "project" and len(node.expressions) == 1:
        expr = node.expressions[0]
        if expr.HasField("unresolved_function"):
            op = expr.unresolved_function.function_name
            if op not in FUNCTIONS:
                return "other", op, "function outside deterministic subset"
            family = FUNCTIONS[op]
            # Compare the operator, not the engines' autogenerated output names.
            expr.CopyFrom(
                proto.Expression(
                    alias=proto.Expression.Alias(expr=expr, name=["result"])
                )
            )
        elif expr.WhichOneof("expr_type") not in {
            "unresolved_attribute",
            "alias",
            "cast",
        }:
            return family, op, "unsupported projection shape"
    elif kind == "aggregate":
        family = "aggregate"
        if node.group_type != proto.Aggregate.GROUP_TYPE_GROUPBY:
            return family, op, "non-ordinary grouping"
        for index, expr in enumerate(node.aggregate_expressions):
            if not expr.HasField("alias"):
                expr.CopyFrom(
                    proto.Expression(
                        alias=proto.Expression.Alias(expr=expr, name=[f"agg{index}"])
                    )
                )
    elif kind not in {
        "filter",
        "limit",
        "offset",
        "sort",
        "drop",
        "drop_na",
        "fill_na",
        "with_columns",
        "with_columns_renamed",
        "to_df",
        "subquery_alias",
    }:
        return family, op, "relation outside deterministic subset"

    source = node.input
    if not source.HasField("local_relation") or source.local_relation.HasField("data"):
        return family, op, "requires a single schema-only local input"
    table = SCHEMAS.get(source.local_relation.schema)
    if not table:
        return family, op, "no matching test input"
    # Setting the read oneof replaces LocalRelation but preserves common.plan_id.
    source.read.data_source.format = "parquet"
    source.read.data_source.paths.append(f"{table}.parquet")
    return family, op, None
