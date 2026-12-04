"""xr_diag: automatic derived-variable and plot-type discovery for xarray datasets."""

from xr_diag.api.inspector import DatasetInspector
from xr_diag.compute.engine import DerivationEngine
from xr_diag.registry.loader import load_recipes

__all__ = ["DatasetInspector", "DerivationEngine", "load_recipes"]
__version__ = "0.1.0"
