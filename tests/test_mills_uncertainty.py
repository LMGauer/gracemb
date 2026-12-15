import numpy as np
import pandas as pda
import xarray as xr

from gracemb.mills_method import MILLSMethod


class DummyGRACECollectionGrid:
    def __init__(self, ewh_values, sigma_values):
        self.name = "dummy"

        dates = pda.to_datetime(["2020-01-01"])
        lat = np.array([0.0])
        lon = np.array([0.0, 1.0])

        ewh = xr.DataArray(
            np.asarray(ewh_values, dtype=float).reshape(1, 1, 2),
            dims=["date", "lat", "lon"],
            coords={"date": dates, "lat": lat, "lon": lon},
            name="ewh",
        )
        sigma_ewh = xr.DataArray(
            np.asarray(sigma_values, dtype=float).reshape(1, 1, 2),
            dims=["date", "lat", "lon"],
            coords={"date": dates, "lat": lat, "lon": lon},
            name="sigma_ewh",
        )

        self.data = xr.Dataset({"ewh": ewh, "sigma_ewh": sigma_ewh})


def _base_inputs():
    lat = np.array([0.0])
    lon = np.array([0.0, 1.0])
    fp = xr.DataArray(
        np.ones((1, 2), dtype=float),
        dims=["lat", "lon"],
        coords={"lat": lat, "lon": lon},
    )
    interest_area = pda.Series(
        [1.0, 1.0],
        index=pda.MultiIndex.from_tuples([(0.0, 0.0), (0.0, 1.0)], names=["lat", "lon"]),
        name="ratio",
    )
    return fp, interest_area


def test_mills_ignores_uncertainty_weights_when_sigma_contains_zero(monkeypatch):
    grace = DummyGRACECollectionGrid(ewh_values=[10.0, 20.0], sigma_values=[1.0, 0.0])
    method = MILLSMethod(grace, ddk_filter_level=1, le_ddk_filter_level=1, verbose=False)

    fp, interest_area = _base_inputs()

    monkeypatch.setattr("gracemb.mills_method.get_area", lambda *_args, **_kwargs: xr.ones_like(fp))

    captured = {}

    def fake_least_squares(A, y, w=None):
        captured["w"] = w
        return np.array([[2.0], [3.0]]), np.array([0.5, 0.4]), None

    monkeypatch.setattr("gracemb.mills_method.least_squares", fake_least_squares)

    method.compute(fp, fp, interest_area)

    assert captured["w"] is None


def test_mills_uses_inverse_variance_weights_when_sigma_is_valid(monkeypatch):
    grace = DummyGRACECollectionGrid(ewh_values=[10.0, 20.0], sigma_values=[2.0, 4.0])
    method = MILLSMethod(grace, ddk_filter_level=1, le_ddk_filter_level=1, verbose=False)

    fp, interest_area = _base_inputs()

    monkeypatch.setattr("gracemb.mills_method.get_area", lambda *_args, **_kwargs: xr.ones_like(fp))

    captured = {}

    def fake_least_squares(A, y, w=None):
        captured["w"] = w
        return np.array([[2.0], [3.0]]), np.array([0.5, 0.4]), None

    monkeypatch.setattr("gracemb.mills_method.least_squares", fake_least_squares)

    method.compute(fp, fp, interest_area)

    np.testing.assert_allclose(captured["w"], np.array([1.0 / 4.0, 1.0 / 16.0]))


def test_mills_multizone_sigma_combination(monkeypatch):
    grace = DummyGRACECollectionGrid(ewh_values=[5.0, 5.0], sigma_values=[1.0, 1.0])
    method = MILLSMethod(grace, ddk_filter_level=1, le_ddk_filter_level=1, verbose=False)
    # Isolate the combination of the fitted coefficient uncertainties
    method.include_residual_variance = False
    method.include_spatial_correlation = False

    fp, interest_area = _base_inputs()
    fp_list = [fp.copy(), fp.copy()]

    monkeypatch.setattr("gracemb.mills_method.get_area", lambda *_args, **_kwargs: xr.ones_like(fp))

    def fake_least_squares(A, y, w=None):
        # [slope_z0, slope_z1, offset_z0, offset_z1]
        x = np.array([[1.0], [2.0], [3.0], [4.0]])
        x_sigma = np.array([3.0, 4.0, 12.0, 5.0])
        return x, x_sigma, None

    monkeypatch.setattr("gracemb.mills_method.least_squares", fake_least_squares)

    result = method.compute(fp_list, fp_list, interest_area)

    # Slope and offset of a zone are combined in quadrature (no covariance given)
    sigma_zone0 = np.sqrt(3.0**2 + 12.0**2)
    sigma_zone1 = np.sqrt(4.0**2 + 5.0**2)
    # Zones are summed linearly in each cell
    sigma_per_cell = sigma_zone0 + sigma_zone1

    # Two cells in the grid, area=1 for both, linear integration over cells.
    expected_sigma_volume = 2 * sigma_per_cell * 1e-5

    np.testing.assert_allclose(result.loc[pda.Timestamp("2020-01-01"), "sigma_volume"], expected_sigma_volume)


def test_mills_ignores_uncertainty_weights_when_sigma_contains_nan(monkeypatch):
    grace = DummyGRACECollectionGrid(ewh_values=[10.0, 20.0], sigma_values=[1.0, np.nan])
    method = MILLSMethod(grace, ddk_filter_level=1, le_ddk_filter_level=1, verbose=False)

    fp, interest_area = _base_inputs()

    monkeypatch.setattr("gracemb.mills_method.get_area", lambda *_args, **_kwargs: xr.ones_like(fp))

    captured = {}

    def fake_least_squares(A, y, w=None):
        captured["w"] = w
        return np.array([[2.0], [3.0]]), np.array([0.5, 0.4]), None

    monkeypatch.setattr("gracemb.mills_method.least_squares", fake_least_squares)

    method.compute(fp, fp, interest_area)

    assert captured["w"] is None
