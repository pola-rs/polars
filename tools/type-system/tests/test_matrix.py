import polars as pl
import pytest
from polars.testing import assert_schema_equal

from numeric_matrix import CASES, inputs, projection
from spark_reference import EXAMPLES, compare, validate
from typing_checks import observe


@pytest.fixture(scope="module")
def frame():
    return inputs()


@pytest.mark.parametrize("personality", ["native", "sql"])
@pytest.mark.parametrize("name", CASES)
def test_matrix_schema(frame, name, personality):
    query = frame.lazy().select(out=projection(CASES[name], personality))
    planned, result = observe(query)
    assert result.shape == (frame.height, 1)
    assert_schema_equal(planned, result.schema)


@pytest.mark.parametrize(
    ("name", "native", "sql"),
    [
        ("mul_column_i16_i32", [], []),
        ("mul_column_d10s2_d20s6", ["dtype", "values"], ["dtype"]),
        ("rem_column_i32_i32", ["values"], []),
        ("add_scalar_i8_lit", [], []),
        ("add_overflow_i64", ["ARITHMETIC_OVERFLOW"], ["ARITHMETIC_OVERFLOW"]),
        ("div_zero_i32", ["DIVIDE_BY_ZERO"], ["DIVIDE_BY_ZERO"]),
    ],
)
def test_spark_differences(frame, name, native, sql):
    for personality, expected in [("native", native), ("sql", sql)]:
        query = frame.lazy().select(out=projection(CASES[name], personality))
        assert compare(query, EXAMPLES[name]) == expected


def test_exact_numeric_comparison():
    query = pl.LazyFrame({"out": [2**53 + 1]})
    reference = {"dtype": "Float64", "values": [float(2**53)]}
    assert compare(query, reference) == ["dtype", "values"]


def test_missing_observation(frame):
    assert len(CASES) == 5 * 8**2 + 4
    incomplete = dict.fromkeys(CASES)
    del incomplete["mul_column_i16_i32"]
    with pytest.raises(ValueError, match="mul_column_i16_i32"):
        validate(incomplete, frame)
