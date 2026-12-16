import polars as pl
import pytest

def test_constructor_non_strict_schema_17956() -> None:
    schema = {
        "logged_event": pl.Struct(
            [
                pl.Field(
                    "completetask",
                    pl.Struct(
                        [
                            pl.Field(
                                "parameters",
                                pl.List(
                                    pl.Struct(
                                        [
                                            pl.Field(
                                                "numericarray",
                                                pl.Struct(
                                                    [
                                                        pl.Field(
                                                            "value", pl.List(pl.Float64)
                                                        ),
                                                    ]
                                                ),
                                            ),
                                        ]
                                    )
                                ),
                            ),
                        ]
                    ),
                ),
            ]
        ),
    }

    data = {
        "logged_event": {
            "completetask": {
                "parameters": [
                    {
                        "numericarray": {
                            "value": [
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                431,
                                430.5,
                                431,
                                431,
                                431,
                            ]
                        }
                    }
                ]
            }
        }
    }

    lazyframe = pl.LazyFrame(
        [data],
        schema=schema,
        strict=False,
    )
    assert lazyframe.collect().to_dict(as_series=False) == {
        "logged_event": [
            {
                "completetask": {
                    "parameters": [
                        {
                            "numericarray": {
                                "value": [
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    431.0,
                                    430.5,
                                    431.0,
                                    431.0,
                                    431.0,
                                ]
                            }
                        }
                    ]
                }
            }
        ]
    }

def test_strict_struct_extra_fields_31549() -> None:
    with pytest.raises(pl.exceptions.SchemaError):
        pl.Series(
            [{"a": 1, "extra": 99}],
            dtype=pl.Struct({"a": pl.Int64}),
            strict=True,
        )

    with pytest.raises(pl.exceptions.SchemaError):
        pl.Series(
            [{"a": {"x": 1, "extra_inner": 2}}],
            dtype=pl.Struct({"a": pl.Struct({"x": pl.Int64})}),
            strict=True,
        )

    with pytest.raises(pl.exceptions.SchemaError):
        pl.Series(
            [[{"a": 1, "extra": 2}]],
            dtype=pl.List(pl.Struct({"a": pl.Int64})),
            strict=True,
        )

    s = pl.Series(
        [{"a": 1, "extra": 99}],
        dtype=pl.Struct({"a": pl.Int64}),
        strict=False,
    )
    assert s.to_list() == [{"a": 1}]