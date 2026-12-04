# xr_diag

Automated discovery, computation and independent validation of derived
atmospheric variables in `xarray` datasets.

`xr_diag` detects variable *roles* in an arbitrary dataset (CF
`standard_name` → per-collection family aliases → fallback aliases →
coordinate synthesis), materialises them against a canonical variable map
(units hints → transforms → accepted-units gates), computes **52 derived
variables** through MetPy/custom/statistical backends, renders them through
three plot backends (matplotlib/Cartopy, earthkit-plots, MetPy Skew-T), and
scores every product with an independent confidence check.

## Install

```bash
pip install .              # core
pip install .[all]         # + plotting, earthkit, UI, intake extras
```

## Quick start

```python
from xr_diag import DatasetInspector

insp = DatasetInspector(ds)
insp.available_products()          # what this dataset supports
insp.compute("cape")               # derived variable as a DataArray
insp.plot("wind_speed", kind="contourf", backend="earthkit")
insp.plot("cape", backend="metpy", lon=150.0, lat=-30.0)   # Skew-T
```

## Verification

The test suite exercises the detection, materialisation, computation,
plotting and verification layers:

```bash
python -m pytest tests/
```

## License

MIT — see `LICENSE`.
