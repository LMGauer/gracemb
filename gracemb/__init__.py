"""gracemb: regional mass balance from GRACE / GRACE-FO with leakage correction.

gracemb estimates the mass (volume) variations of a source of interest
(lake, reservoir, glacier, ...) delimited by a shapefile, from gridded
GRACE / GRACE-FO solutions handled by :class:`gracetbox.GRACECollectionGrid`.

The filtering needed to reduce the noise of GRACE / GRACE-FO gravity fields
spreads the signal of the source over its surroundings (outward leakage) and
brings the surrounding mass variations into the source (inward leakage).
Three methods are available:

- :class:`MILLSMethod`: MItigating Leakage through Least-Squares (MILLS),
  which corrects both outward and inward leakage using only the source
  geometry and the filter applied to the GRACE / GRACE-FO solution;
- :class:`IntegrationMethod`: direct integration of the filtered signal over
  the source, without leakage correction;
- :class:`ScalingFactorMethod`: integration rescaled by a time-independent
  scaling factor (integral ratio or least-squares), which corrects outward
  leakage only.

:class:`Compute` chains the background corrections (dealiasing, GIA) with one
of these methods.
"""

import importlib.metadata
import os

from .mills_method import MILLSMethod
from .integration_method import IntegrationMethod
from .scaling_factor_method import ScalingFactorMethod
from .compute import Compute
from .method import Method


def _read_version() -> str:
    """Read the package version.

    The single source of truth is the repository-root ``VERSION`` file (also
    read by ``pyproject.toml``). Reading it directly, when present, keeps
    ``__version__`` in sync with a live edit to that file without
    reinstalling -- but that file only exists next to an editable/source
    checkout. When running from an installed distribution with no repository
    around it, fall back to the version recorded in the installed metadata.
    """
    root_version_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "VERSION"
    )
    if os.path.isfile(root_version_file):
        with open(root_version_file) as version_file:
            return version_file.read().strip()
    try:
        return importlib.metadata.version("gracemb")
    except importlib.metadata.PackageNotFoundError:
        return "0+unknown"


__version__ = _read_version()

__all__ = ["MILLSMethod", "IntegrationMethod", "ScalingFactorMethod", "Compute", "Method"]