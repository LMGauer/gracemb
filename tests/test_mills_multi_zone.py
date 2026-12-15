import numpy as np
import pytest
import xarray as xr
import pandas as pda
import pandas as pd
from gracemb.mills_method import MILLSMethod
from gracetbox import GRACECollectionGrid


def make_fake_grace_grid(dates, lat, lon):
    # Minimal fake GRACECollectionGrid-like object with necessary attributes
    class FakeData:
        def __init__(self, dates, lat, lon):
            tuples = []
            values = []
            sigma_vals = []
            for d in dates:
                for la in lat:
                    for lo in lon:
                        tuples.append((d, (la, lo)))
                        values.append(1.0)  # uniform ewh
                        sigma_vals.append(0.1)
            index = pd.MultiIndex.from_tuples([(t[0], t[1]) for t in tuples], names=["date", "spatial"])
            df_ewh = pda.Series(values, index=index).to_frame('ewh')
            df_sigma = pda.Series(sigma_vals, index=index).to_frame('sigma_ewh')

            class Wrapper:
                def __init__(self, df):
                    self._df = df
                def to_dataframe(self, name=None):
                    return self._df

            self.ewh = Wrapper(df_ewh)
            self.sigma_ewh = Wrapper(df_sigma)

    class FakeGrid:
        def __init__(self, dates, lat, lon):
            self.data = FakeData(dates, lat, lon)
            self.name = 'fake'
            # mimic minimal processing metadata expected by infer_filter_used
            self.processing = []

    return FakeGrid(dates, lat, lon)


def test_multi_zone_heterogeneous_prior_not_implemented():
    dates = np.array(['2001-01-01', '2001-02-01'], dtype='datetime64')
    lat = np.array([0.0, 1.0])
    lon = np.array([0.0, 1.0])

    # Fake fingerprint zones (two zones) on a 2x2 grid to avoid SH filter zero-division
    fp0 = xr.DataArray(np.array([[1.0, 0.0],[0.0, 0.0]]), dims=("lat","lon"), coords={"lat":lat, "lon":lon})
    fp1 = xr.DataArray(np.array([[0.0, 1.0],[0.0, 0.0]]), dims=("lat","lon"), coords={"lat":lat, "lon":lon})

    prior0 = xr.DataArray(np.array([[2.0, 0.0],[0.0, 0.0]]), dims=("lat","lon"), coords={"lat":lat, "lon":lon})
    prior1 = xr.DataArray(np.array([[0.0, 1.0],[0.0, 0.0]]), dims=("lat","lon"), coords={"lat":lat, "lon":lon})

    # Minimal fake GRACE grid
    grace = make_fake_grace_grid(dates, lat, lon)

    method = MILLSMethod(grace)

    # Monkeypatch filter function to avoid heavy external deps in unit test
    import gracemb.utils as pwm_utils
    import gracemb.mills_method as mm
    # patch both referenced symbols to avoid heavy external deps
    pwm_utils.apply_sh_filter2fingerprint = lambda fingerprint, *args, **kwargs: fingerprint
    mm.apply_sh_filter2fingerprint = lambda fingerprint, *args, **kwargs: fingerprint

    # Build a spatial interest_area Series indexed by (lat, lon)
    tuples = [(la, lo) for la in lat for lo in lon]
    spatial_index = pd.MultiIndex.from_tuples(tuples, names=['lat','lon'])
    interest_area = pda.Series([1] * len(tuples), index=spatial_index)

    # Heterogeneous patterns are not supported for multi-zone sources
    with pytest.raises(NotImplementedError):
        method.compute([fp0, fp1], [fp0, fp1], interest_area, heterogeneous_prior_raw_xr=[prior0, prior1])
