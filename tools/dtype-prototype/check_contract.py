import pytest
from _dtype_prototype import resolve

import polars as pl


@pytest.mark.resolver_only
def test_int128_result_feeds_structural_rule():
    status, intermediate, reason = resolve("concat_list", [pl.Int64, pl.UInt64])
    assert (status, intermediate, reason) == ("typed", pl.List(pl.Int128), None)
    assert resolve("list.to_array", [intermediate], width=2) == (
        "typed",
        pl.Array(pl.Int128, 2),
        None,
    )


@pytest.mark.resolver_only
def test_recursive_diagnostic_boundaries():
    unknown = pl.Struct({"x": pl.Array(pl.List(pl.Unknown), 2)})
    assert resolve("concat_arr", [pl.Int64, unknown]) == (
        "unsupported",
        None,
        'operand[1].field["x"].element.element: unresolved dtype',
    )
    target = pl.Struct({"x": pl.List(pl.Decimal(2, 3))})
    with pytest.raises(ValueError, match=r'target\.field\["x"\]\.element: .*decimal'):
        resolve("cast", [pl.Null], target=target)
    # Struct rejects duplicates at construction, but the field list remains mutable.
    dup = pl.Struct({"x": pl.Int32})
    dup.fields.append(pl.Field("x", pl.Int16))
    with pytest.raises(
        ValueError, match=r'operand\[0\]\.element\.field\["x"\]: duplicate'
    ):
        resolve("concat_arr", [pl.List(dup)])


@pytest.mark.resolver_only
def test_recursive_cast_diagnostic():
    source = pl.Struct({"outer": pl.List(pl.Struct({"a": pl.Int8}))})
    target = pl.Struct({"outer": pl.List(pl.Struct({"b": pl.Int8}))})
    assert resolve("cast", [source], target=target) == (
        "invalid",
        None,
        'target.field["outer"].element: strict cast requires the same ordered fields',
    )


@pytest.mark.resolver_only
def test_kernel_absence_is_not_invalidity():
    dtype = pl.Array(pl.Boolean, 1)
    assert resolve("arr.dot", [dtype, dtype])[0] == "unsupported"


@pytest.mark.resolver_only
def test_wrong_arity_before_decoding_cast_target():
    assert (
        resolve("cast", [pl.Int8], target=pl.Struct({"x": pl.Decimal}))[0]
        == "unsupported"
    )
    with pytest.raises(ValueError, match="wrong number of operands"):
        resolve("cast", [], target=pl.List)
    with pytest.raises(ValueError, match="wrong number of operands"):
        resolve("cast", [pl.Int8, pl.Int8], target=pl.Decimal(2, -1))


@pytest.mark.resolver_only
@pytest.mark.parametrize(
    "decimal",
    [
        pl.Decimal(2, -1),
        pl.Decimal(2, 0.5),
        pl.Decimal(2, 2**128),
        pl.Decimal(2**128, 1),
    ],
)
def test_unrepresentable_decimal_metadata(decimal):
    nested = pl.Struct({"x": pl.List(decimal)})
    with pytest.raises(ValueError, match=r'target\.field\["x"\]\.element: .*decimal'):
        resolve("cast", [pl.Int8], target=nested)
    with pytest.raises(
        ValueError, match=r'operand\[0\]\.field\["x"\]\.element: .*decimal'
    ):
        resolve("concat_arr", [nested])


@pytest.mark.resolver_only
def test_unrepresentable_array_width():
    with pytest.raises(ValueError, match=r'target\.field\["a"\]: .*array width'):
        resolve("cast", [pl.Int8], target=pl.Struct({"a": pl.Array(pl.Int8, -1)}))
