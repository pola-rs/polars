import operator
from decimal import Decimal as D

import pytest
from _dtype_prototype import resolve
from harness import assert_typed, observe

import polars as pl


@pytest.mark.parametrize("names", [("d", "i"), ("i", "d")])
@pytest.mark.parametrize(
    ("dtype", "decimal", "integer", "value"),
    [
        (pl.Decimal(3, 2), "1.50", 1, "2.50"),
        (pl.Decimal(38, 0), "9" * 38, -1, "9" * 37 + "8"),
        (pl.Decimal(38, 0), "9" * 38, 1, None),
        (pl.Decimal(38, 38), "0." + "9" * 38, 0, "0." + "9" * 38),
    ],
)
def test_decimal_integer_add(names, dtype, decimal, integer, value):
    df = pl.DataFrame(
        {"d": [D(decimal)], "i": [integer]}, schema={"d": dtype, "i": pl.Int64}
    )
    a, b = map(pl.col, names)
    observed = observe(df, names, "add", df.lazy().select(out=a + b))
    expected = pl.Decimal(38, dtype.scale)
    if value is not None:
        assert assert_typed(observed, expected).item() == D(value)
    else:
        spec, plan, result = observed
        assert spec == ("typed", expected, None)
        assert expected.is_(plan)
        assert isinstance(result, pl.exceptions.ComputeError)
        assert "overflow in decimal addition" in str(result)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (pl.Decimal(5, 2), pl.Decimal(6, 3), pl.Decimal(6, 3)),
        (pl.Decimal(7, 2), pl.Decimal(3, 3), pl.Decimal(8, 3)),
        (pl.Decimal(38, 0), pl.Decimal(3, 3), pl.Decimal(38, 3)),
    ],
)
def test_decimal_coalesce(a, b, expected):
    df = pl.DataFrame(
        {"a": [D("2"), None], "b": [None, D("0.333")]}, schema={"a": a, "b": b}
    )
    for names in (["a", "b"], ["b", "a"]):
        q = df.lazy().select(out=pl.coalesce(names))
        assert assert_typed(observe(df, names, "coalesce", q), expected).to_list() == [
            D(2),
            D("0.333"),
        ]


def test_common_result_does_not_type_decimal_arithmetic():
    df = pl.DataFrame(
        {"a": [D("2.50")], "b": [D("0.333")]},
        schema={"a": pl.Decimal(5, 2), "b": pl.Decimal(6, 3)},
    )
    q = df.lazy().select(out=pl.col("a") + pl.col("b"))
    spec, plan, result = observe(df, ["a", "b"], "add", q)
    assert spec[0] == "unsupported"
    assert pl.Decimal(38, 3).is_(plan) and plan.is_(result.dtype)
    assert result.item() == D("2.833")


@pytest.mark.parametrize("zone", [None, "UTC"])
@pytest.mark.parametrize(
    ("dt", "du", "out", "timestamp", "delta", "plus", "minus"),
    [
        ("ms", "us", "ms", 10, 2000, 12, 8),
        ("us", "ms", "ms", 10000, 2, 12, 8),
        ("ns", "us", "us", 10000, 2, 12, 8),
        ("ns", "ns", "ns", 10, 2, 12, 8),
    ],
)
def test_datetime_duration(dt, du, zone, out, timestamp, delta, plus, minus):
    df = pl.DataFrame(
        {"t": [timestamp], "d": [delta]},
        schema={"t": pl.Datetime(dt, zone), "d": pl.Duration(du)},
    )
    for names, op, fn, value in [
        (["t", "d"], "add", operator.add, plus),
        (["d", "t"], "add", operator.add, plus),
        (["t", "d"], "sub", operator.sub, minus),
    ]:
        q = df.lazy().select(out=fn(*map(pl.col, names)))
        result = assert_typed(observe(df, names, op, q), pl.Datetime(out, zone))
        assert result.to_physical().item() == value


def test_duration_minus_datetime():
    df = pl.DataFrame(
        {"d": [2000], "t": [10]},
        schema={"d": pl.Duration("us"), "t": pl.Datetime("ms", "UTC")},
    )
    q = df.lazy().select(out=pl.col("d") - pl.col("t"))
    spec, plan, result = observe(df, ["d", "t"], "sub", q)
    assert spec[0] == "invalid"
    assert isinstance(result, pl.exceptions.InvalidOperationError)
    assert "sub operation not supported" in str(result)
    if pl.Datetime("ms", "UTC").is_(plan):
        pytest.xfail(
            "duration - datetime plans a timestamp but collection rejects subtraction"
        )
    assert isinstance(plan, pl.exceptions.InvalidOperationError)


@pytest.mark.parametrize(
    ("left", "right", "error"),
    [
        (pl.Enum(["a", "b"]), pl.Enum(["a", "b"]), None),
        (pl.Enum(["a", "b"]), pl.Enum(["b", "a"]), "Enum mismatch"),
        (pl.Categorical("t5"), pl.Categorical("t5"), None),
        (pl.Categorical("t5"), pl.Categorical("other"), "Categories name mismatch"),
    ],
)
def test_domain_equality(left, right, error):
    df = pl.DataFrame(
        {"a": ["a", "b"], "b": ["b", "b"]}, schema={"a": left, "b": right}
    )
    q = df.lazy().select(out=pl.col("a") == pl.col("b"))
    observed = observe(df, ["a", "b"], "eq", q)
    if error is None:
        assert assert_typed(observed, pl.Boolean).to_list() == [False, True]
    else:
        if isinstance(left, pl.Enum):
            assert df["a"].to_physical()[0] == df["b"].to_physical()[0] == 0
        spec, plan, result = observed
        assert spec[0] == "invalid"
        assert isinstance(result, pl.exceptions.SchemaError) and error in str(result)
        if pl.Boolean.is_(plan):
            pytest.xfail(
                "eq plans Boolean before collection checks the logical domains"
            )
        assert isinstance(plan, pl.exceptions.SchemaError)


@pytest.mark.parametrize(
    ("value_dtype", "value"), [(pl.String, "answer"), (pl.List(pl.Int16), [7, 9])]
)
def test_map_get_wider_needle(value_dtype, value):
    df = pl.DataFrame(
        {"m": [{44: value}, {44: value}, {}, None], "k": [44, 300, 44, 44]},
        schema={"m": pl.Map(pl.Int8, value_dtype), "k": pl.Int64},
    )
    q = df.lazy().select(out=pl.col("m").map.get(pl.col("k")))
    assert assert_typed(
        observe(df, ["m", "k"], "map.get", q), value_dtype
    ).to_list() == [value, None, None, None]


@pytest.mark.resolver_only
@pytest.mark.parametrize("value", [pl.String, pl.Binary, pl.List])
def test_map_key_validation_precedes_value_coverage(value):
    with pytest.raises(ValueError, match=r"operand\[0\]\.key: invalid map key dtype"):
        resolve("map.get", [pl.Map(pl.Null, value), pl.Int64])


@pytest.mark.resolver_only
def test_map_metadata_boundaries():
    assert resolve("map.get", [pl.Map(pl.Int8, pl.List(pl.Unknown)), pl.Int64]) == (
        "unsupported",
        None,
        "operand[0].value.element: unresolved dtype",
    )


@pytest.mark.resolver_only
def test_enum_requires_a_dtype_not_a_python_type_name():
    impostor = type("Enum", (), {"categories": pl.Series(["a"])})()
    with pytest.raises(TypeError):
        resolve("eq", [impostor, pl.Enum(["a"])])


@pytest.mark.resolver_only
@pytest.mark.parametrize("labels", [["a", "a"], ["a", None], [1]])
def test_enum_metadata_is_fallible_even_inside_containers(labels):
    domain = pl.Enum(["a"])
    domain.categories = pl.Series(labels)
    with pytest.raises(ValueError, match=r"operand\[0\]:"):
        resolve("eq", [domain, pl.Enum(["a"])])
    with pytest.raises(ValueError, match=r"operand\[0\]\.element:"):
        resolve("concat_arr", [pl.List(domain)])


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("values", [["123"], ["123", "bad"]])
def test_nested_parse_cast(strict, values):
    src = pl.List(pl.Struct({"n": pl.String}))
    target = pl.List(pl.Struct({"n": pl.Int64}))
    df = pl.DataFrame({"s": [[{"n": x} for x in values], [], None]}, schema={"s": src})
    q = df.lazy().select(out=pl.col("s").cast(target, strict=strict))
    observed = observe(df, ["s"], "cast", q, target=target, strict=strict)
    if strict and "bad" in values:
        spec, plan, result = observed
        assert spec == ("typed", target, None)
        assert target.is_(plan)
        assert isinstance(result, pl.exceptions.InvalidOperationError) and "bad" in str(
            result
        )
    else:
        assert assert_typed(observed, target).to_list() == [
            [{"n": 123} if x == "123" else {"n": None} for x in values],
            [],
            None,
        ]


@pytest.mark.resolver_only
@pytest.mark.parametrize(
    ("op", "inputs"),
    [
        ("add", [pl.Array(pl.Decimal(3, 2), 1), pl.Array(pl.Int64, 1)]),
        ("add", [pl.Array(pl.Datetime("ms"), 1), pl.Array(pl.Duration("us"), 1)]),
        ("concat_arr", [pl.Enum(["a"]), pl.Enum(["a"])]),
        ("list.get", [pl.List(pl.Categorical("t5")), pl.Int64]),
        ("concat_arr", [pl.Datetime("ms", "UTC")]),
        ("eq", [pl.Enum(["a"]), pl.String]),
        ("eq", [pl.Enum, pl.Enum([])]),
        ("coalesce", [pl.Decimal(3, 1)] * 3),
        ("add", [pl.Datetime("us", "Europe/Paris"), pl.Duration("us")]),
        ("map.get", [pl.Map(pl.Int8, pl.String), pl.Float64]),
    ],
)
def test_family_coverage_is_operation_local(op, inputs):
    assert resolve(op, inputs)[0] == "unsupported"
