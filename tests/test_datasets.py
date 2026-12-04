import numpy as np

from xr_diag.datasets import demo_dataset, WB_ALIASES


def test_demo_dataset_has_sounding_roles():
    ds = demo_dataset()
    for v in ("u", "v", "t", "q", "p"):
        assert v in ds.data_vars, v
    assert "plev" in ds.dims
    assert ds["t"].attrs["standard_name"] == "air_temperature"


def test_wb_aliases():
    assert WB_ALIASES["t"] == "air_temperature"
    assert WB_ALIASES["q"] == "specific_humidity"
