"""Tests for the CCAM (hq89) onboarding: the time-covering facet filter on the generic selector (pure pandas, no GADI access) and the family-generic loader delegation (GADI-only — skipped where the ccam-hq89 catalog is not mounted)."""

import os

import pandas as pd
import pytest

from xr_diag.intake_loader import (
    _time_covering_mask,
    load_ccam_dataset,
    select_cmip5_rows,
)

CCAM_CATALOG = "/g/data/dk92/catalog/v2/esm/ccam-hq89/catalog.json"


def _catalog(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "project_id",
            "variable_id",
            "experiment_id",
            "frequency",
            "member_id",
            "version",
            "time_range",
            "path",
        ],
    )


def _rows(time_ranges, variable="ta", project="NorESM2-MM"):
    return [
        (
            project,
            variable,
            "historical",
            "mon",
            "r1i1p1f1",
            "v1",
            tr,
            f"/p/{tr}_{variable}.nc",
        )
        for tr in time_ranges
    ]


def test_time_filter_selects_covering_file():
    df = _catalog(_rows(["200001-200512", "201401-201412"]))
    paths, info = select_cmip5_rows(
        df, ["ta"], experiment="historical", frequency="mon", time="200512"
    )
    assert "200001-200512" in paths[0]
    assert info["time"] == "200512"


def test_time_filter_without_coverage_raises():
    df = _catalog(_rows(["201401-201412"]))
    with pytest.raises(ValueError, match="cover time"):
        select_cmip5_rows(
            df, ["ta"], experiment="historical", frequency="mon", time="200512"
        )


def test_time_filter_keeps_model_grouping():
    """The covering filter runs BEFORE model grouping, so the chosen model must provide the variable at the target time."""
    df = _catalog(
        _rows(["200001-200512"], project="ModelA")
        + _rows(["201401-201412"], project="ModelB")
    )
    paths, info = select_cmip5_rows(
        df, ["ta"], experiment="historical", frequency="mon", time="200512"
    )
    assert info["model"] == "ModelA"
    assert "200001-200512" in paths[0]


def test_time_covering_mask_spans_and_bare_stamps():
    """The span filter shared by the selectors: 'lo-hi' spans cover the months between their ends; a bare stamp covers itself only."""
    df = pd.DataFrame(
        {"time_range": ["200001-200512", "201401-201412", "200512", "200501"]}
    )
    mask, col = _time_covering_mask(df, "200512")
    assert col == "time_range"
    assert list(mask) == [True, False, True, False]


def test_time_covering_mask_prefers_time_range_column():
    """Column priority follows the (time_range, period, date_range) tuple order of the facet lookup, not the DataFrame's column order."""
    df = pd.DataFrame(
        {"period": ["200001-200512"], "time_range": ["209901-209912"]}
    )
    mask, col = _time_covering_mask(df, "200512")
    assert col == "time_range"
    assert list(mask) == [False]


def test_time_covering_mask_no_span_column_is_none():
    df = pd.DataFrame({"path": ["/p/a.nc"], "start_time": ["200001"]})
    mask, col = _time_covering_mask(df, "200512")
    assert mask is None
    assert col is None


def test_ccam_default_stems_include_zg():
    """The default stems include zg; every caller relying on the default (gallery fields) must get it without passing stems explicitly."""
    import inspect

    assert "zg" in inspect.signature(load_ccam_dataset).parameters[
        "stems"
    ].default


@pytest.mark.skipif(
    not os.path.exists(CCAM_CATALOG), reason="ccam-hq89 catalog only on GADI"
)
def test_load_ccam_dataset_stacks_levels():
    ds, info = load_ccam_dataset(stems=("ta", "ua", "va", "hus", "zg"))
    for v in ("ta", "ua", "va", "hus", "zg"):
        assert v in ds.data_vars
        assert ds[v].attrs.get("standard_name")
    assert "plev" in ds.coords
    assert ds["plev"].attrs.get("units") == "hPa"
    assert info["frequency"] == "mon"
    assert ds["zg"].attrs.get("standard_name") == "geopotential_height"
    assert ds["zg"].attrs.get("units") == "m"
    assert ds["zg"].sizes["plev"] == ds["ta"].sizes["plev"]
