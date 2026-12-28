"""asterofit: asteroseismic grid modelling."""

from .config import Config
from .dnu import get_model_Dnu, get_obs_Dnu
from .matching import match_modes
from .params import user_setup_params
from .pipeline import Grid
from .surface import get_surface_correction, get_surface_correction_prescribed

# the class was called `grid` before; both names are supported.
grid = Grid

__version__ = "0.2.0"

__all__ = [
    "Config",
    "Grid",
    "get_model_Dnu",
    "get_obs_Dnu",
    "get_surface_correction",
    "get_surface_correction_prescribed",
    "grid",
    "match_modes",
    "user_setup_params",
]
