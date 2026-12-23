from __future__ import annotations

import pytest

import polars as pl


@pytest.fixture(params=["own", "global", "uint8"])
def category_mapping(request: pytest.FixtureRequest) -> pl.Categories:
    if request.param == "global":
        return pl.Categories()
    if request.param == "uint8":
        return pl.Categories.random(physical=pl.UInt8)
    return pl.Categories.random()
