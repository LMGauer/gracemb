r"""MItigating Leakage through Least-Squares (MILLS) leakage correction.

MILLS corrects the time-varying outward and inward leakage of filtered
GRACE / GRACE-FO solutions. It only needs the linear filter applied to the
GRACE / GRACE-FO solution and the geometry of the source of interest, and
proceeds in three steps:

1. Simulating outward leakage: the unity synthetic signal :math:`H_1`, the
   fraction of each grid cell covered by the source, is converted to
   spherical harmonics and filtered with the same linear operator :math:`F`
   as the GRACE / GRACE-FO solution, giving :math:`F(H_1)`.
2. Least-squares adjustment: for each month, the filtered GRACE / GRACE-FO
   field :math:`G_\mathrm{obs}` is regressed on :math:`F(H_1)` within the
   source by weighted linear least squares,
   :math:`G_\mathrm{obs} = a\,F(H_1) + b`. The slope :math:`a` is the
   contrast between the source and background amplitudes (outward leakage),
   the offset :math:`b` the background level (inward leakage).
3. Rescaling: :math:`H_1` is scaled by :math:`a + b`, the leakage-free
   source amplitude :math:`m_\mathrm{src}`, and integrated over the source.

In the code, the unity synthetic signal is called the *fingerprint*.
"""

import os
import pickle
from copy import deepcopy
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pda
import xarray as xr
from multimethod import multimethod
from gracetbox import GRACECollectionGrid
from gracetbox.utils import least_squares
from tqdm.autonotebook import tqdm

from .method import Method
from .utils import (apply_sh_filter2fingerprint, get_area, get_grid,
                    infer_filter_used,
                    shapefile2fingerprint)


class MILLSMethod(Method):
    r"""MItigating Leakage through Least-Squares (MILLS) leakage correction.

    For each month, the filtered GRACE / GRACE-FO equivalent water height
    :math:`G_\mathrm{obs}` within the source of interest is fitted by weighted
    linear least squares as

    .. math::

        G_\mathrm{obs} = a\,F(H_1) + b,

    where :math:`F(H_1)` is the unity synthetic signal of the source (fraction of
    each grid cell covered by the source) filtered like the GRACE / GRACE-FO
    solution. The slope :math:`a = m_\mathrm{src} - m_\mathrm{bkg}` is the
    contrast between the source and background amplitudes and the offset
    :math:`b = m_\mathrm{bkg}` the background level contributing to the signal
    within the source (inward leakage). The leakage-free signal
    :math:`(a + b)\,H_1` is integrated over the source. Without offset
    (``add_background=False``), :math:`m_\mathrm{src} = a` and MILLS assumes no
    mass variations around the source, like a scaling factor correction.

    The weights are the inverse variances of ``sigma_ewh``, used only when all
    of them are positive and finite.

    Parameters
    ----------
    grace_collection_grid : gracetbox.GRACECollectionGrid
        Filtered gridded GRACE / GRACE-FO solutions, with ``ewh`` and
        ``sigma_ewh`` (cm).
    buffer : int or None, default 0
        Area used for the least-squares adjustment. ``0``: the source of interest
        itself; a positive value: the source enlarged by a buffer of that many
        km; ``None``: every cell where :math:`F(H_1)` is defined.
    threshold : float or None, optional
        If set, keep only the cells where :math:`F(H_1)` reaches at least
        ``threshold`` times its maximum.
    add_background : bool, default True
        If True, fit the offset :math:`b` together with the slope :math:`a`.
    ddk_filter_level, le_ddk_filter_level : int or None, optional
        DDK and Lobe-Edge (LE) filter levels applied to :math:`H_1`. They must
        match the filtering of the GRACE / GRACE-FO solution: when both are None,
        the filters are inferred from its processing steps.
    gaussian_filter_radius : int or None, optional
        Radius in km of the Gaussian filter applied to :math:`H_1`.
    lmax : int or None, optional
        Maximum spherical-harmonic degree kept in :math:`F(H_1)`.
    proj : str, default "EPSG:6933"
        Equal-area projection used for buffers and cell areas.
    use_area_col : str, default ""
        Stored for reference; not used in the computation.
    store_steps : bool, default False
        If True and an output directory is given, write the intermediate
        products (monthly data, regressions, rescaled signals).
    verbose : bool, default False
        If True, print progress information.

    Attributes
    ----------
    include_residual_variance : bool
        If True (default), add the residual scatter of the fit to the
        uncertainty of :math:`m_\mathrm{src}`.
    include_spatial_correlation : bool
        If True (default), inflate the uncertainty to account for GRACE /
        GRACE-FO errors correlated over the filter footprint.

    Notes
    -----
    A heterogeneous source can be described by a unity spatial pattern
    :math:`H_s` (``heterogeneous_prior_raw_xr`` in :meth:`compute`). The fit then
    becomes :math:`G_\mathrm{obs} = m_\mathrm{src}\,F(H_s) +
    m_\mathrm{bkg}\,(I - F(H_1))` and the leakage-free signal is
    :math:`m_\mathrm{src}\,H_s`. Heterogeneous patterns are only supported
    for single-zone sources.

    Uncertainty estimation is under active development: treat ``sigma_volume``
    and ``sigma_height`` as provisional.

    Examples
    --------
    >>> from gracetbox import GRACECollectionGrid
    >>> from gracemb import MILLSMethod
    >>> grace = GRACECollectionGrid().read_pickle("solution.pkl")  # doctest: +SKIP
    >>> method = MILLSMethod(grace)  # doctest: +SKIP
    >>> df = method.compute("source.shp")  # doctest: +SKIP
    """
    
    name: str = "MILLS"
    region: str = ""
    
    def __init__(self, grace_collection_grid: GRACECollectionGrid, buffer:int|None=0, threshold:float|None=None, add_background:bool=True, ddk_filter_level:int|None=None, le_ddk_filter_level:int|None=None, gaussian_filter_radius:int|None=None, lmax:int|None=None, proj:str="EPSG:6933", use_area_col:str="", store_steps:bool=False, verbose:bool=False) -> None:
        
        assert threshold is None or (threshold >= -1 and threshold <= 1), "Threshold value must be in the [0, 1] interval."
        
        self.threshold: float|None = threshold
        self.add_background: bool = add_background
        self.ddk_filter_level: int|None = ddk_filter_level
        self.le_ddk_filter_level: int|None = le_ddk_filter_level
        self.gaussian_filter_radius: int|None = gaussian_filter_radius
        self.lmax: int|None = lmax
        self.use_area_col: str = use_area_col

        # Uncertainty propagation options
        self.include_residual_variance: bool = True   # Default: include residual variance
        self.include_spatial_correlation: bool = True  # Default: include spatial correlation
        super().__init__(grace_collection_grid, buffer, proj=proj, store_steps=store_steps, verbose=verbose)
        
        if self.ddk_filter_level is None and self.le_ddk_filter_level is None:
            parameters = infer_filter_used(self.grace_collection_grid, verbose=self.verbose)
            
            self.ddk_filter_level = parameters.get("ddk_filter_level")
            self.le_ddk_filter_level = parameters.get("le_ddk_filter_level")
            self.gaussian_filter_radius = parameters.get("gaussian_filter_radius")

    @staticmethod
    def _build_weight_from_sigma(sigma_values: np.ndarray | None) -> np.ndarray | None:
        """Return the least-squares weights from the GRACE / GRACE-FO uncertainties.

        The weights are the inverse variances ``1 / sigma**2``. If at least one
        sigma is missing or not representative (<= 0), None is returned and the
        monthly regression is not weighted.
        """
        if sigma_values is None:
            return None
        
        sigma_values = np.asarray(sigma_values, dtype=float)
        if sigma_values.size == 0:
            return None
        
        if not np.all(np.isfinite(sigma_values)):
            return None
        
        if np.any(sigma_values <= 0):
            return None
        
        return 1.0 / np.square(sigma_values)

    @staticmethod
    def _extract_residual_variance(X_design: np.ndarray, y_obs: np.ndarray, X_coef: np.ndarray, weight: np.ndarray | None) -> float:
        """Return the residual standard error of a least-squares fit.

        The weighted residual variance is
        ``sigma^2 = sum(w_i * v_i^2) / (n_obs - n_param)``; its square root is
        returned.

        Parameters
        ----------
        X_design : numpy.ndarray
            Design matrix, shape ``(n_obs, n_param)``.
        y_obs : numpy.ndarray
            Observation vector, shape ``(n_obs, 1)``.
        X_coef : numpy.ndarray
            Fitted coefficients, shape ``(n_param,)``.
        weight : numpy.ndarray or None
            Weights, or None for uniform weighting.

        Returns
        -------
        float
            Residual standard error; 0 when ``n_obs <= n_param``.
        """
        n_obs, n_param = X_design.shape
        if n_obs <= n_param:
            return 0.0
            
        residuals = y_obs.flatten() - (X_design @ X_coef)
        
        if weight is not None and np.isfinite(weight).all():
            sigma_res_sq = np.sum(weight * residuals**2) / (n_obs - n_param)
        else:
            sigma_res_sq = np.sum(residuals**2) / (n_obs - n_param)
            
        return float(np.sqrt(sigma_res_sq)) if sigma_res_sq >= 0 else 0.0

    @staticmethod
    def _combine_uncertainties_with_covariance(sigma_terms: list[float], cov_matrix: np.ndarray | None = None, 
                                                residual_sigma: float = 0.0) -> float:
        """Combine uncertainty terms with their covariances and the residual error.

        ``sigma_total^2 = sum(sigma_i^2) + 2 * sum_{i<j} Cov_ij + sigma_residual^2``

        Parameters
        ----------
        sigma_terms : list of float
            Uncertainty terms (e.g. ``sigma_a``, ``sigma_b``).
        cov_matrix : numpy.ndarray or None, optional
            Covariance matrix of the coefficients.
        residual_sigma : float, default 0.0
            Residual standard error.

        Returns
        -------
        float
            Combined uncertainty.
        """
        sigma_sq = np.sum(np.square(sigma_terms))
        
        if cov_matrix is not None and cov_matrix.shape[0] > 1:
            for i in range(cov_matrix.shape[0]):
                for j in range(i+1, cov_matrix.shape[1]):
                    sigma_sq += 2 * cov_matrix[i, j]
        
        sigma_sq += residual_sigma**2
            
        return float(np.sqrt(np.maximum(sigma_sq, 0.0)))

    @staticmethod
    def _filter_effective_radius_km(ddk_filter_level: int | None, le_ddk_filter_level: int | None, gaussian_filter_radius: int | None) -> float:
        r"""Return the effective half-power correlation radius (km) of a filter.

        Values derived from the filter kernels shipped with gracetbox:

        - DDK1 to DDK8: from the half-power degree :math:`l_{1/2}` of the diagonal
          of the kernel matrix (:func:`gracetbox.processing.filter.filter_ddk.read_ddk_filter`),
          using :math:`r_\mathrm{eff} = \pi R_\mathrm{Earth} / l_{1/2}`;
        - DDK7 + Lobe-Edge: the DDK7 value (300 km) is used. The half-amplitude
          crossover of the Lobe-Edge transfer (:math:`l \approx 36.6`, i.e.
          about 546 km) is kept in a comment for reference.

        A Gaussian filter returns its radius, and 500 km is used when no filter is
        known.
        """
        _DDK_RADIUS_KM: dict[int, int] = {
                        1: 929, 2: 632, 3: 467, 4: 432,
                        5: 367, 6: 344, 7: 300, 8: 284,
        }
        _LE_DDK_RADIUS_KM: dict[int, int] = {
            # 7: 546,  # half-amplitude crossover of the Lobe-Edge transfer (not used)
            7: 300,
        }
        if le_ddk_filter_level is not None and le_ddk_filter_level in _LE_DDK_RADIUS_KM:
            return float(_LE_DDK_RADIUS_KM[le_ddk_filter_level])
        if ddk_filter_level is not None and ddk_filter_level in _DDK_RADIUS_KM:
            return float(_DDK_RADIUS_KM[ddk_filter_level])
        if gaussian_filter_radius is not None:
            return float(gaussian_filter_radius)
        return 500.0  # fallback: typical GRACE correlation length

    @staticmethod
    def _spatial_error_correlation_scale(num_cells: int, region_area_km2: float, filter_radius_km: float) -> float:
        """Return the scale factor accounting for spatially correlated errors.

        GRACE / GRACE-FO errors are correlated over the filter footprint
        (Wahr et al., 2006).
        The effective number of independent observations is
        ``n_eff = max(1, A_region / (pi * r_filter^2))`` and the uncertainty is
        inflated by ``scale = sqrt(n_cells / n_eff)``.

        Parameters
        ----------
        num_cells : int
            Number of grid cells in the region.
        region_area_km2 : float
            Area of the region in km².
        filter_radius_km : float
            Effective half-power radius of the filter in km.

        Returns
        -------
        float
            Scale factor, at least 1, applied to ``sigma_volume``.
        """
        if num_cells <= 1:
            return 1.0
        filter_area_km2 = np.pi * filter_radius_km ** 2
        n_eff = max(1.0, region_area_km2 / filter_area_km2)
        scale = float(np.sqrt(num_cells / n_eff))
        return max(1.0, scale)

    @staticmethod
    def _combine_sigma_quadrature(*sigma_terms: float) -> float:
        """Return the quadratic sum of the finite uncertainty terms."""
        sigma_arr = np.asarray(sigma_terms, dtype=float)
        sigma_arr = sigma_arr[np.isfinite(sigma_arr)]
        if sigma_arr.size == 0:
            return 0.0
        return float(np.sqrt(np.sum(np.square(sigma_arr))))

    @staticmethod
    def _integrate_sigma_volume(
        extracted_sigma_signal: xr.DataArray,
        area_xr: xr.DataArray,
        spatial_correlation_scale: float = 1.0,
    ) -> pda.DataFrame:
        """Integrate cell-wise uncertainty using linear summation."""
        sigma_volume_xr = (extracted_sigma_signal * 1e-5 * area_xr).sum(dim=["lat", "lon"])
        sigma_volume_xr = sigma_volume_xr * float(spatial_correlation_scale)
        return sigma_volume_xr.to_dataframe("sigma_volume")
    
    @multimethod
    def compute(self, shapefile_fn: str, out_dir: str="", heterogeneous_prior_raw_xr: xr.DataArray|list[xr.DataArray]|None=None) -> pda.DataFrame:       
        """Compute the MILLS mass balance of the source of interest.

        ``compute`` dispatches on its arguments (it is a
        :class:`multimethod.multimethod`). The usual call only takes the shapefile;
        the other signatures accept precomputed unity synthetic signals:

        - ``compute(shapefile_fn, out_dir="", heterogeneous_prior_raw_xr=None)``
        - ``compute(shapefile_fn, fingerprint_raw_xr, out_dir="", ...)``: with
          :math:`H_1`;
        - ``compute(shapefile_fn, fingerprint_raw_xr, fingerprint_filtered_xr, out_dir="", ...)``:
          with :math:`H_1` and :math:`F(H_1)`;
        - ``compute(fingerprint_raw_xr, fingerprint_filtered_of_interest_xr, interest_area, out_dir="", ...)``:
          with :math:`H_1`, :math:`F(H_1)` restricted to the adjustment area, and
          that area.

        Parameters
        ----------
        shapefile_fn : str
            Path to the shapefile delimiting the source. A shapefile with several
            features gives one zone per feature: each zone has its own slope and
            offset, all fitted in a single regression.
        out_dir : str, default ""
            If set, :math:`H_1`, :math:`F(H_1)`, the adjustment area and the result
            (``mills_variations.csv``) are written there.
        heterogeneous_prior_raw_xr : xarray.DataArray, optional
            Unity spatial pattern :math:`H_s` of a heterogeneous source, used
            instead of :math:`H_1`. Single-zone sources only.

        Returns
        -------
        pandas.DataFrame
            Time series indexed by date with the columns ``volume`` (mass
            change of the source of interest, km³), ``height`` (mean equivalent
            water height over the source, cm), ``surface`` (area of the source,
            km²), ``sigma_volume`` (km³) and ``sigma_height`` (cm). For a
            multi-zone source, ``volume_z<i>``, ``height_z<i>``,
            ``surface_z<i>`` and their uncertainties are added for each zone.

        Raises
        ------
        NotImplementedError
            If ``heterogeneous_prior_raw_xr`` is given for a multi-zone source.
        """
        
        self.region_name: str = shapefile_fn.split(os.sep)[-1].replace('.shp','')
        fingerprint_raw_xr = shapefile2fingerprint(shapefile_fn, get_grid(self.grace_collection_grid), proj=self.proj, verbose=self.verbose)
        
        if out_dir:
            if isinstance(fingerprint_raw_xr, list):
                for i, fingerprint_raw in enumerate(fingerprint_raw_xr):
                    fingerprint_raw.to_netcdf(os.path.join(out_dir, f'fingerprint_raw_z{i}.nc'))
            else:
                fingerprint_raw_xr.to_netcdf(os.path.join(out_dir, 'fingerprint_raw.nc'))
                            
        return self.compute(shapefile_fn, fingerprint_raw_xr, out_dir, heterogeneous_prior_raw_xr=heterogeneous_prior_raw_xr)
    
    @multimethod
    def compute(self, shapefile_fn: str, fingerprint_raw_xr: xr.DataArray|list[xr.DataArray], out_dir: str="", heterogeneous_prior_raw_xr: xr.DataArray|list[xr.DataArray]|None=None) -> pda.DataFrame:
        """Filter the unity synthetic signal, then compute the mass balance."""
        
        fingerprint_filtered_xr = apply_sh_filter2fingerprint(fingerprint_raw_xr, self.ddk_filter_level, self.le_ddk_filter_level, self.gaussian_filter_radius, self.lmax)
        if out_dir:
            if isinstance(fingerprint_filtered_xr, list):
                for i, fingerprint_filtered in enumerate(fingerprint_filtered_xr):
                    fingerprint_filtered.to_netcdf(os.path.join(out_dir, f'fingerprint_filtered_z{i}.nc'))
            else:
                fingerprint_filtered_xr.to_netcdf(os.path.join(out_dir, 'fingerprint_filtered.nc'))

        return self.compute(shapefile_fn, fingerprint_raw_xr, fingerprint_filtered_xr, out_dir, heterogeneous_prior_raw_xr=heterogeneous_prior_raw_xr)
        
    @multimethod
    def compute(self, shapefile_fn: str, fingerprint_raw_xr: xr.DataArray|list[xr.DataArray], fingerprint_filtered_xr: xr.DataArray|list[xr.DataArray], out_dir: str="", heterogeneous_prior_raw_xr: xr.DataArray|list[xr.DataArray]|None=None) -> pda.DataFrame:
        """Build the adjustment area from the buffer and threshold, then compute."""
            
        if isinstance(self.buffer, int) and self.buffer != 0:
            interest_area = shapefile2fingerprint(shapefile_fn, get_grid(self.grace_collection_grid), buffer=self.buffer, proj=self.proj, verbose=self.verbose)
        elif self.buffer == 0:
            interest_area = deepcopy(fingerprint_raw_xr)
        else:
            if isinstance(fingerprint_filtered_xr, list):
                interest_area = [fingerprint_filtered_xr[i]/fingerprint_filtered_xr[i] for i in range(len(fingerprint_filtered_xr))]
            else:
                interest_area = fingerprint_filtered_xr/fingerprint_filtered_xr
            
        if self.threshold is not None:            
            if isinstance(interest_area, list):
                for i in range(len(interest_area)):
                    threshold_filtered = self.threshold * fingerprint_filtered_xr[i].max()
                    interest_area[i] *= (fingerprint_filtered_xr[i] >= threshold_filtered) * 1.0
            else:
                threshold_filtered = self.threshold * fingerprint_filtered_xr.max()
                interest_area *= (fingerprint_filtered_xr >= threshold_filtered) * 1.0

        fingerprint_filtered_of_interest_xr = deepcopy(fingerprint_filtered_xr)
        
        if isinstance(interest_area, list):
            for i in range(len(interest_area)):
                fingerprint_filtered_of_interest_xr[i] = fingerprint_filtered_of_interest_xr[i] * ( ( interest_area[i] > 0 ) *1.0 )
                if out_dir and self.store_steps:
                    fingerprint_filtered_of_interest_xr[i].to_netcdf(os.path.join(out_dir, f'fingerprint_filtered_of_interest_z{i}.nc'))
                    ( (fingerprint_filtered_of_interest_xr[i] != 0 ) *1.0 ).to_netcdf(os.path.join(out_dir, f'offset_z{i}.nc'))
                    
            interest_area = sum(interest_area)
            
        else:
            fingerprint_filtered_of_interest_xr = fingerprint_filtered_of_interest_xr * ( ( interest_area > 0 ) *1.0 )
            if out_dir and self.store_steps:
                fingerprint_filtered_of_interest_xr.to_netcdf(os.path.join(out_dir, 'fingerprint_filtered_of_interest_z.nc'))
                                
        if out_dir:
            interest_area.to_netcdf(os.path.join(out_dir, 'interest_area.nc'))
            
        interest_area = np.ceil(interest_area).to_dataframe('ratio').ratio
                        
        return self.compute(fingerprint_raw_xr, fingerprint_filtered_of_interest_xr, interest_area, out_dir,
                            heterogeneous_prior_raw_xr=heterogeneous_prior_raw_xr)
    
    @multimethod
    def compute(self, fingerprint_raw_xr: xr.DataArray|list[xr.DataArray], fingerprint_filtered_of_interest_xr: xr.DataArray|list[xr.DataArray], interest_area: pda.Series, out_dir: str="", heterogeneous_prior_raw_xr: xr.DataArray|list[xr.DataArray]|None=None) -> pda.DataFrame:
        """Fit the slope and offset for each month and integrate the rescaled signal."""
        
        spatial_index = (interest_area > 0)
        num_spatial_cells = int(np.count_nonzero(np.asarray(spatial_index.values)))
        
        area_xr = get_area(self.grace_collection_grid, proj=self.proj)
        spatial_correlation_scale = 1.0
        if self.include_spatial_correlation:
            filter_radius_km = self._filter_effective_radius_km(self.ddk_filter_level, self.le_ddk_filter_level, self.gaussian_filter_radius)
            region_area_km2 = float((area_xr * (spatial_index * 1.0).to_xarray()).sum().values)
            spatial_correlation_scale = self._spatial_error_correlation_scale(
                num_spatial_cells, region_area_km2, filter_radius_km
            )
        
        if out_dir:
            area_xr.to_netcdf(os.path.join(out_dir, 'area.nc'))
        
        grace_data_pda = self.grace_collection_grid.data.ewh.to_dataframe(name='ewh')
        grace_sigma_data = self.grace_collection_grid.data.sigma_ewh.to_dataframe(name='sigma_ewh')
        
        # Precompute dates.unique() once
        dates = grace_data_pda.index.get_level_values('date').unique().to_numpy()  # to_numpy() is faster
                
        extracted_signal, extracted_sigma_signal = [], []
        if isinstance(fingerprint_raw_xr, xr.DataArray) and isinstance(fingerprint_filtered_of_interest_xr, xr.DataArray):
            if heterogeneous_prior_raw_xr is not None:
                if not isinstance(heterogeneous_prior_raw_xr, xr.DataArray):
                    raise TypeError("heterogeneous_prior_raw_xr must be an xarray.DataArray when provided.")
                if not heterogeneous_prior_raw_xr.lat.identical(fingerprint_raw_xr.lat) or not heterogeneous_prior_raw_xr.lon.identical(fingerprint_raw_xr.lon):
                    raise ValueError("Heterogeneous prior grid must share the same latitude and longitude coordinates as the fingerprint grid.")

                heterogeneous_prior_filtered_xr = apply_sh_filter2fingerprint(
                    heterogeneous_prior_raw_xr,
                    self.ddk_filter_level,
                    self.le_ddk_filter_level,
                    self.gaussian_filter_radius,
                    self.lmax,
                )
                if out_dir:
                    heterogeneous_prior_filtered_xr.to_netcdf(os.path.join(out_dir, 'heterogeneous_prior_filtered.nc'))
                heterogeneous_prior_filtered_pda = heterogeneous_prior_filtered_xr.to_dataframe(name='hetero_ratio').loc[spatial_index]

            fingerprint_filtered_pda = fingerprint_filtered_of_interest_xr.to_dataframe(name='ratio').loc[spatial_index]
            spatial_indices = fingerprint_filtered_pda.index
            idx = pda.IndexSlice
            grace_data_pda_spatial = grace_data_pda[grace_data_pda.index.droplevel(0).isin(spatial_indices)]
            grace_sigma_data_spatial = grace_sigma_data[grace_sigma_data.index.droplevel(0).isin(spatial_indices)]
                        
            for date in tqdm(dates, desc="Computing MB for each date", disable=(not self.verbose)):
                
                data = pda.concat([grace_data_pda_spatial.loc[date], grace_sigma_data_spatial.loc[date], fingerprint_filtered_pda], axis=1)
                data['offset'] = 1.0
                
                weight = self._build_weight_from_sigma(data['sigma_ewh'].values if "sigma_ewh" in data else None)
                
                if heterogeneous_prior_raw_xr is not None:
                    # Align F(H_s) on the same grid cells (same order) as the observations in `data`
                    hetero_values = heterogeneous_prior_filtered_pda['hetero_ratio'].reindex(data.index).values
                    design_matrix = np.column_stack([
                        hetero_values,
                        (1.0 - data['ratio'].values),
                    ]) if self.add_background else hetero_values[:, None]
                else:
                    design_matrix = data[['ratio','offset']].values

                X, X_sigma, X_cov = least_squares(design_matrix, data[['ewh']].values, weight)

                if heterogeneous_prior_raw_xr is not None:
                    a = float(X[0,0])
                    b = float(X[1,0]) if self.add_background else 0.0   # offset b = background level m_bkg (stored with store_steps)
                    sigma_a = float(X_sigma[0])
                    coef = a
                    residual_sigma = 0.0
                    if self.include_residual_variance:
                        residual_sigma = self._extract_residual_variance(
                            design_matrix,
                            data[['ewh']].values,
                            X[:,0],
                            weight
                        )
                    coef_sigma = float(np.sqrt(sigma_a**2 + residual_sigma**2))
                else:
                    (a, b) = X[:,0]
                    (sigma_a, sigma_b) = X_sigma
                    coef = (a + b) if self.add_background else a
                    residual_sigma = 0.0
                    if self.include_residual_variance:
                        residual_sigma = self._extract_residual_variance(
                            data[['ratio','offset']].values, 
                            data[['ewh']].values,
                            X[:,0],
                            weight
                        )
                    if self.add_background:
                        sigma_terms = [sigma_a, sigma_b]
                        cov_use = X_cov if X_cov is not None and X_cov.shape == (2, 2) else None
                        coef_sigma = self._combine_uncertainties_with_covariance(
                            sigma_terms, 
                            cov_use, 
                            residual_sigma,
                        )
                    else:
                        coef_sigma = self._combine_uncertainties_with_covariance(
                            [sigma_a],
                            None,
                            residual_sigma,
                        )

                extracted_signal.append(heterogeneous_prior_raw_xr * coef if heterogeneous_prior_raw_xr is not None else fingerprint_raw_xr * coef)
                extracted_sigma_signal.append(abs(heterogeneous_prior_raw_xr if heterogeneous_prior_raw_xr is not None else fingerprint_raw_xr) * coef_sigma)
                
                if out_dir and self.store_steps:
                    grace_solution_name = self.grace_collection_grid.name
                    
                    grace_data_dir = os.path.join(out_dir, "Monthly_GRACE_Data")
                    os.makedirs(grace_data_dir, exist_ok=True)
                    (self.grace_collection_grid.data.sel({'date':date}).drop('date') * (spatial_index*1.0).to_xarray()).to_netcdf(os.path.join(grace_data_dir, f'{grace_solution_name}_{date}.nc'))
                    
                    regression_dir = os.path.join(out_dir, "Linear_Regression")
                    os.makedirs(regression_dir, exist_ok=True)
                    with open(os.path.join(regression_dir, f'regression_{grace_solution_name}_{date}.pkl'), 'wb') as f:
                        pickle.dump((data, {"slope":a, "offset":b}), f)
                        
                    extracted_signal_dir = os.path.join(out_dir, "Extracted_Signal")
                    os.makedirs(extracted_signal_dir, exist_ok=True)
                    extracted_signal[-1].to_netcdf(os.path.join(extracted_signal_dir, f'extracted_signal_{grace_solution_name}_{date}.nc'))
            
            extracted_signal = xr.DataArray(extracted_signal, dims=["date", "lat", "lon"], coords={"date":dates, "lat":fingerprint_raw_xr.lat, "lon":fingerprint_raw_xr.lon})
            extracted_sigma_signal = xr.DataArray(extracted_sigma_signal, dims=["date", "lat", "lon"], coords={"date":dates, "lat":fingerprint_raw_xr.lat, "lon":fingerprint_raw_xr.lon})
            
            surface = float((fingerprint_raw_xr * area_xr).sum().values)

            variations_df = (extracted_signal * 1e-5 * area_xr).sum(dim=["lat", "lon"]).to_dataframe('volume')                  # Volume variation in km3
            variations_df['height'] = variations_df['volume'] * 1e5 / surface                                                   # Height variation in cm
            variations_df['surface'] = surface                                                                                  # Surface in km2
            sigma_variations_df = self._integrate_sigma_volume(
                extracted_sigma_signal,
                area_xr,
                spatial_correlation_scale=spatial_correlation_scale,
            )
            variations_df = pda.concat([variations_df, sigma_variations_df], axis=1)
            
            if out_dir: 
                variations_df.to_csv(os.path.join(out_dir, "mills_variations.csv"))
        
        
        elif isinstance(fingerprint_raw_xr, list) and isinstance(fingerprint_filtered_of_interest_xr, list):
            # Multi-zone extraction. Heterogeneous patterns H_s are not supported
            # here: the background columns below use 1 - F(H_s) instead of
            # 1 - F(H_1), the offsets are read even without background and the
            # rescaling uses a + b instead of a. Use one zone per computation.
            if heterogeneous_prior_raw_xr is not None:
                raise NotImplementedError("Heterogeneous patterns (heterogeneous_prior_raw_xr) are not supported for multi-zone sources yet. Compute each zone separately.")
                if not isinstance(heterogeneous_prior_raw_xr, list):
                    raise TypeError("For multi-zone compute(), provide heterogeneous_prior_raw_xr as a list of xr.DataArray (one per zone).")
                if len(heterogeneous_prior_raw_xr) != len(fingerprint_raw_xr):
                    raise ValueError("Length of heterogeneous_prior_raw_xr list must equal number of fingerprint zones.")

                # Filter each pattern H_s and keep pandas series aligned with spatial_index
                heterogeneous_prior_filtered_pda_list = []
                for i, prior in enumerate(heterogeneous_prior_raw_xr):
                    if not isinstance(prior, xr.DataArray):
                        raise TypeError(f"heterogeneous_prior_raw_xr[{i}] must be an xarray.DataArray.")
                    if not prior.lat.identical(fingerprint_raw_xr[i].lat) or not prior.lon.identical(fingerprint_raw_xr[i].lon):
                        raise ValueError(f"heterogeneous_prior_raw_xr[{i}] grid must share lat/lon with fingerprint_raw_xr[{i}].")
                    prior_filtered = apply_sh_filter2fingerprint(prior, self.ddk_filter_level, self.le_ddk_filter_level, self.gaussian_filter_radius, self.lmax)
                    if out_dir:
                        prior_filtered.to_netcdf(os.path.join(out_dir, f'heterogeneous_prior_filtered_z{i}.nc'))
                    heterogeneous_prior_filtered_pda_list.append(prior_filtered.to_dataframe(name=f'ratio_z{i}').loc[spatial_index])

            extracted_signal_zone = {f'zone_{i}':[] for i in range(len(fingerprint_raw_xr))}
            extracted_sigma_signal_zone = {f'zone_{i}':[] for i in range(len(fingerprint_raw_xr))}

            # Build fingerprint_filtered_pda: F(H_s) columns when heterogeneous
            # patterns are provided, else F(H_1) columns, followed by one offset
            # column per zone (1 over the adjustment area of that zone).
            ratio_pd_list = []
            for i, fingerprint_filtered in enumerate(fingerprint_filtered_of_interest_xr):
                if heterogeneous_prior_raw_xr is not None:
                    ratio_pd_list.append(heterogeneous_prior_filtered_pda_list[i])
                else:
                    ratio_pd_list.append(fingerprint_filtered.to_dataframe(name=f'ratio_z{i}').loc[spatial_index])
            offset_pd_list = [((fingerprint_filtered != 0).astype(float)).to_dataframe(name=f'offset_z{i}').loc[spatial_index] for (i,fingerprint_filtered) in enumerate(fingerprint_filtered_of_interest_xr)]
            fingerprint_filtered_pda = pda.concat(ratio_pd_list + offset_pd_list, axis=1)
            
            # Precompute column names once (before the loop)
            ratio_columns = list(filter(lambda x: x.startswith('ratio_z'), fingerprint_filtered_pda.columns))
            offset_columns = list(filter(lambda x: x.startswith('offset_z'), fingerprint_filtered_pda.columns))
            
            # Pre-filter GRACE data with the spatial index upfront
            spatial_indices = fingerprint_filtered_pda.index
            grace_data_pda_spatial = grace_data_pda[grace_data_pda.index.droplevel(0).isin(spatial_indices)]
            grace_sigma_data_spatial = grace_sigma_data[grace_sigma_data.index.droplevel(0).isin(spatial_indices)]
            
            # Optimization: pre-combine grace_data and grace_sigma before the loop
            grace_combined = pda.concat([grace_data_pda_spatial, grace_sigma_data_spatial], axis=1)
        
            for date in tqdm(dates, desc="Computing MB for each date", disable=(not self.verbose)):
                # Optimization: one concat instead of two
                data = pda.concat([grace_combined.loc[date], fingerprint_filtered_pda], axis=1)
            
                weight = self._build_weight_from_sigma(data['sigma_ewh'].values if "sigma_ewh" in data else None)
                
                # Build design matrix. If heterogeneous patterns H_s were
                # provided, use their filtered versions F(H_s) as the
                # left-hand columns (one per zone). Optionally include
                # background columns (I - F(H_1)) per zone when
                # `add_background` is True. Otherwise use the uniform layout:
                # one F(H_1) column and one offset column per zone.
                if heterogeneous_prior_raw_xr is not None:
                    n_z = len(fingerprint_raw_xr)
                    # prior columns (already aligned pandas Series)
                    prior_cols = [heterogeneous_prior_filtered_pda_list[i].values.flatten() for i in range(n_z)]
                    if self.add_background:
                        background_cols = [(1.0 - fingerprint_filtered_pda[f'ratio_z{i}'].values) for i in range(n_z)]
                        design_matrix = np.column_stack(prior_cols + background_cols)
                    else:
                        design_matrix = np.column_stack(prior_cols)
                else:
                    design_matrix = data[ratio_columns + offset_columns].values

                X, X_sigma, X_cov = least_squares(design_matrix, data[['ewh']].values, weight)
                X = X[:,0]
                               
                # Optimization: compute the total sum directly instead of creating extracted_signal_temp
                total_signal = None
                total_sigma_signal = None
                for i in range(len(fingerprint_raw_xr)):
                    # Per-zone slope `a` and offset `b` are stored consecutively in X
                    # as [a_0, ..., a_n, b_0, ..., b_n]. Extract uncertainties and
                    # combine them with the residual variance and local covariance.
                    a = X[i]
                    b = X[len(fingerprint_raw_xr) + i]

                    sigma_a = X_sigma[i]
                    sigma_b = X_sigma[len(fingerprint_raw_xr) + i]

                    coef = a + b if self.add_background else a
                    residual_sigma = 0.0
                    if self.include_residual_variance:
                        residual_sigma = self._extract_residual_variance(
                            data[ratio_columns + offset_columns].values,
                            data[['ewh']].values,
                            X,
                            weight,
                        )

                    cov_block = None
                    if X_cov is not None and X_cov.ndim == 2:
                        cov_block = X_cov[np.ix_([i, len(fingerprint_raw_xr) + i], [i, len(fingerprint_raw_xr) + i])]

                    if self.add_background:
                        sigma_terms = [sigma_a, sigma_b]
                        coef_sigma = self._combine_uncertainties_with_covariance(sigma_terms, cov_block, residual_sigma)
                    else:
                        coef_sigma = self._combine_uncertainties_with_covariance([sigma_a], None, residual_sigma)
                    
                    zone_signal = fingerprint_raw_xr[i] * coef
                    zone_sigma_signal = abs(fingerprint_raw_xr[i]) * coef_sigma
                    
                    extracted_signal_zone[f'zone_{i}'].append(zone_signal)
                    extracted_sigma_signal_zone[f'zone_{i}'].append(zone_sigma_signal)
                    
                    # Direct accumulation instead of list + sum
                    if total_signal is None:
                        total_signal = zone_signal
                        total_sigma_signal = zone_sigma_signal
                    else:
                        total_signal = total_signal + zone_signal
                        total_sigma_signal = total_sigma_signal + zone_sigma_signal
                
                    if out_dir and self.store_steps:
                        grace_solution_name = self.grace_collection_grid.name
                                
                        extracted_signal_dir = os.path.join(out_dir, "Extracted_Signal")
                        os.makedirs(extracted_signal_dir, exist_ok=True)
                        zone_signal.to_netcdf(os.path.join(extracted_signal_dir, f'extracted_signal_z{i}_{grace_solution_name}_{date}.nc'))
                    
                extracted_signal.append(total_signal)
                extracted_sigma_signal.append(total_sigma_signal)
                                
                if out_dir and self.store_steps:
                    grace_solution_name = self.grace_collection_grid.name
                    
                    grace_data_dir = os.path.join(out_dir, "Monthly_GRACE_Data")
                    os.makedirs(grace_data_dir, exist_ok=True)
                    (self.grace_collection_grid.data.sel({'date':date}).drop('date') * (spatial_index*1.0).to_xarray()).to_netcdf(os.path.join(grace_data_dir, f'{grace_solution_name}_{date}.nc'))
                    
                    regression_dir = os.path.join(out_dir, "Linear_Regression")
                    os.makedirs(regression_dir, exist_ok=True)
                    with open(os.path.join(regression_dir, f'regression_{grace_solution_name}_{date}.pkl'), 'wb') as f:
                        pickle.dump((data, {f"slope_z{i}":X[i] for i in range(len(fingerprint_raw_xr))} | {f"offset_z{i}":X[len(fingerprint_raw_xr)+i] for i in range(len(fingerprint_raw_xr))}), f)
                        
                    extracted_signal_dir = os.path.join(out_dir, "Extracted_Signal")
                    os.makedirs(extracted_signal_dir, exist_ok=True)
                    extracted_signal[-1].to_netcdf(os.path.join(extracted_signal_dir, f'extracted_signal_{grace_solution_name}_{date}.nc'))
                    
                    extracted_sigma_signal_dir = os.path.join(out_dir, "Extracted_Sigma_Signal")
                    os.makedirs(extracted_sigma_signal_dir, exist_ok=True)
                    extracted_sigma_signal[-1].to_netcdf(os.path.join(extracted_sigma_signal_dir, f'extracted_sigma_signal_{grace_solution_name}_{date}.nc'))
                
            surface = float((sum(fingerprint_raw_xr) * area_xr).sum().values)
                        
            extracted_signal = xr.DataArray(extracted_signal, dims=["date", "lat", "lon"], coords={"date":dates, "lat":fingerprint_raw_xr[-1].lat, "lon":fingerprint_raw_xr[-1].lon})
            extracted_sigma_signal = xr.DataArray(extracted_sigma_signal, dims=["date", "lat", "lon"], coords={"date":dates, "lat":fingerprint_raw_xr[-1].lat, "lon":fingerprint_raw_xr[-1].lon})
            
            variations_df = (extracted_signal * 1e-5 * area_xr).sum(dim=["lat", "lon"]).to_dataframe('volume')      # Volume variation in km3
            variations_df['height'] = variations_df['volume'] * 1e5 / surface                                       # Height variation in cm
            variations_df['surface'] = surface                                                                      # Surface in km2
            sigma_variations_df = self._integrate_sigma_volume(
                extracted_sigma_signal,
                area_xr,
                spatial_correlation_scale=spatial_correlation_scale,
            )
            variations_df = pda.concat([variations_df, sigma_variations_df], axis=1)
            
            variations_zone_df, sigma_variations_df = {}, {}
            for i in range(len(fingerprint_raw_xr)):
                extracted_signal_zone[f'zone_{i}'] = xr.DataArray(extracted_signal_zone[f'zone_{i}'], dims=["date", "lat", "lon"], coords={"date":dates, "lat":fingerprint_raw_xr[i].lat, "lon":fingerprint_raw_xr[i].lon})
                extracted_sigma_signal_zone[f'zone_{i}'] = xr.DataArray(extracted_sigma_signal_zone[f'zone_{i}'], dims=["date", "lat", "lon"], coords={"date":dates, "lat":fingerprint_raw_xr[i].lat, "lon":fingerprint_raw_xr[i].lon})
                
                surface_zi = float((fingerprint_raw_xr[i] * area_xr).sum().values)
                variations_zone_df[f"zone_{i}"] = (extracted_signal_zone[f'zone_{i}'] * 1e-5 * area_xr).sum(dim=["lat", "lon"]).to_dataframe(f'volume_z{i}')      # Volume variation in km3
                variations_zone_df[f"zone_{i}"][f'height_z{i}'] = variations_zone_df[f"zone_{i}"][f'volume_z{i}'] * 1e5 / surface_zi                                       # Height variation in cm
                variations_zone_df[f"zone_{i}"][f'surface_z{i}'] = surface_zi                                                                   # Surface in km2
                
                sigma_variations_zone_df = self._integrate_sigma_volume(
                    extracted_sigma_signal_zone[f'zone_{i}'],
                    area_xr,
                    spatial_correlation_scale=spatial_correlation_scale,
                ).rename(columns={"sigma_volume": f'sigma_volume_z{i}'})
                variations_zone_df[f"zone_{i}"] = pda.concat([variations_zone_df[f"zone_{i}"], sigma_variations_zone_df], axis=1)
                
            
            variations_df = pda.concat([variations_df] + [variations_zone_df[f'zone_{i}'] for i in range(len(fingerprint_raw_xr))], axis=1)
            
            if out_dir: 
                variations_df.to_csv(os.path.join(out_dir, "mills_variations.csv"))
                
        else:
            raise ValueError("The fingerprint_raw_xr and fingerprint_filtered_of_interest_xr should be either both xr.DataArray or both list of xr.DataArray")
        
        return variations_df.sort_index()
        

    def get_parameters_dict(self) -> dict[str, Any]:
        """Return the tunable parameters.

        Returns
        -------
        dict
            ``add_background``, ``ddk_filter_level`` and ``le_ddk_filter_level``.
        """
        kwargs = {
            'add_background': self.add_background,
            'ddk_filter_level': self.ddk_filter_level,
            'le_ddk_filter_level': self.le_ddk_filter_level,
        }
        return kwargs

    def get_parameters_str(self) -> str:
        """Return a short description of the parameters.

        Returns
        -------
        str
            Text starting with ``", "``.
        """
        return f", Add background={self.add_background}, DDK={self.ddk_filter_level}, LE_DDK={self.le_ddk_filter_level}"

    def set_parameters(self, parameters_dict:dict[str,Any]) -> None:
        """Update the tunable parameters.

        Parameters
        ----------
        parameters_dict : dict
            Any of the keys returned by :meth:`get_parameters_dict`.
        """
        if 'add_background' in parameters_dict:
            self.add_background = parameters_dict['add_background']
        if 'ddk_filter_level' in parameters_dict:
            self.ddk_filter_level = parameters_dict['ddk_filter_level']
        if 'le_ddk_filter_level' in parameters_dict:
            self.le_ddk_filter_level = parameters_dict['le_ddk_filter_level']
