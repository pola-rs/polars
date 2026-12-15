from __future__ import annotations

from typing import cast

import pytest

import polars as pl


@pytest.fixture(
    params=[
        pytest.param(pl.Categories.random, id="own"),
        pytest.param(pl.Categories, id="global"),
        pytest.param(lambda: pl.Categories.random(physical=pl.UInt8), id="uint8"),
    ]
)
def category_mapping(request: pytest.FixtureRequest) -> pl.Categories:
    return cast("pl.Categories", request.param())
