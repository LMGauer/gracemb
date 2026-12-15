import datetime

import numpy as np
import pandas as pda
import xarray as xr
from gracetbox import GRACECollectionGrid

from gracemb import Compute


class RecordingMethod:
    """Minimal method that records what Compute.launch gives it."""

    grace_collection_grid = None

    def compute(self, **kwargs):
        self.kwargs = kwargs
        return pda.DataFrame({"volume": [1.0]})


def _small_solution():
    dates = [datetime.date(2020, m, 15) for m in (1, 2, 3)]
    ewh = xr.DataArray(
        np.arange(12, dtype=float).reshape(3, 2, 2),
        dims=("date", "lat", "lon"),
        coords={"date": dates, "lat": [0.5, 1.5], "lon": [0.5, 1.5]},
    )
    return GRACECollectionGrid().from_xarray(ewh)


def test_launch_passes_corrected_copy_to_method():
    solution = _small_solution()
    reference = solution.data.ewh.values.copy()
    method = RecordingMethod()

    compute = Compute()
    compute.set_parameters(solution, "", "", method, {"shapefile_fn": "source.shp"})
    compute.launch()

    assert method.kwargs == {"shapefile_fn": "source.shp"}
    assert method.grace_collection_grid is not solution
    np.testing.assert_allclose(method.grace_collection_grid.data.ewh.mean("date"), 0.0, atol=1e-12)
    np.testing.assert_array_equal(solution.data.ewh.values, reference)
    assert compute.results.equals(pda.DataFrame({"volume": [1.0]}))


def test_launch_adds_dealiasing_correction():
    solution = _small_solution()
    method = RecordingMethod()

    compute = Compute()
    compute.set_parameters(solution, "", "", method, {"shapefile_fn": "source.shp"})
    compute.dealiasing_correction = solution.copy()
    compute.launch()

    # solution + solution, then temporal mean removed
    expected = 2 * (solution.data.ewh - solution.data.ewh.mean("date"))
    np.testing.assert_allclose(method.grace_collection_grid.data.ewh, expected, atol=1e-12)
