"""Scaling factor leakage correction (integral ratio or least-squares)."""

import os
from copy import deepcopy
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pda
import xarray as xr
from gracetbox import GRACECollectionGrid

from .method import Method
from .utils import (apply_sh_filter2fingerprint, get_area, get_grid,
                    infer_filter_used,
                    shapefile2fingerprint)


class ScalingFactorMethod(Method):
    """Scaling factor leakage correction.

    The integrated signal over the source is multiplied by a time-independent
    scaling factor that compensates the attenuation caused by filtering (outward
    leakage). The factor is derived from the unity synthetic signal :math:`H_1`
    (fraction of each grid cell covered by the source) and its filtered version
    :math:`F(H_1)`, filtered like the GRACE / GRACE-FO solution:

    - ``"integration"``: integral ratio (IR) method, ratio of the unfiltered to
      the filtered signal integrated over the source;
    - ``"least square"``: least-squares (LS) method, area-weighted regression of
      the unfiltered on the filtered source pattern.

    Scaling factors assume no mass variations around the source: inward leakage
    is not corrected.

    Parameters
    ----------
    grace_collection_grid : gracetbox.GRACECollectionGrid
        Gridded GRACE / GRACE-FO solutions.
    sf_method : {"integration", "least square"}, default "integration"
        Integral ratio (IR) or least-squares (LS) scaling factor.
    buffer : int, default 300
        Buffer in km added around the source for the integration.
    ddk_filter_level, le_ddk_filter_level : int or None, optional
        DDK and Lobe-Edge (LE) filter levels applied to :math:`H_1`.
    gaussian_filter_radius : int or None, optional
        Radius in km of the Gaussian filter applied to :math:`H_1`.
    lmax : int or None, optional
        Maximum spherical-harmonic degree kept in :math:`F(H_1)`.
    proj : str, default "EPSG:6933"
        Equal-area projection used for buffers and cell areas.
    store_steps : bool, default False
        Not used by this method.
    verbose : bool, default False
        If True, print progress information.

    Notes
    -----
    When no filter is given, the filters are inferred from the processing steps
    of ``grace_collection_grid`` (see :func:`gracemb.utils.infer_filter_used`).
    Sources made of several separate features are not supported.
    """
    
    name: str = "Scaling factor"
    
    def __init__(self, grace_collection_grid: GRACECollectionGrid, sf_method:Literal["integration","least square"]="integration", buffer:int=300, ddk_filter_level:int|None=None, le_ddk_filter_level:int|None=None, gaussian_filter_radius:int|None=None, lmax:int|None=None, proj:str="EPSG:6933", store_steps:bool=False, verbose:bool=False) -> None:
        
        self.sf_method: Literal["integration","least square"] = sf_method
        self.ddk_filter_level: int|None = ddk_filter_level
        self.le_ddk_filter_level: int|None = le_ddk_filter_level
        self.gaussian_filter_radius: int|None = gaussian_filter_radius
        self.lmax: int|None = lmax
        self.include_spatial_correlation: bool = False
        
        super().__init__(grace_collection_grid, buffer=buffer, proj=proj, store_steps=store_steps, verbose=verbose)

    @staticmethod
    def _filter_effective_radius_km(ddk_filter_level: int | None, le_ddk_filter_level: int | None, gaussian_filter_radius: int | None) -> float:
        """Return an effective correlation radius (km) inferred from filtering."""
        _DDK_RADIUS_KM: dict[int, int] = {
            1: 929, 2: 632, 3: 467, 4: 432,
            5: 367, 6: 344, 7: 300, 8: 284,
        }
        _LE_DDK_RADIUS_KM: dict[int, int] = {
            7: 300,
        }
        if le_ddk_filter_level is not None and le_ddk_filter_level in _LE_DDK_RADIUS_KM:
            return float(_LE_DDK_RADIUS_KM[le_ddk_filter_level])
        if ddk_filter_level is not None and ddk_filter_level in _DDK_RADIUS_KM:
            return float(_DDK_RADIUS_KM[ddk_filter_level])
        if gaussian_filter_radius is not None:
            return float(gaussian_filter_radius)
        return 500.0

    @staticmethod
    def _spatial_error_correlation_scale(num_cells: int, region_area_km2: float, filter_radius_km: float) -> float:
        """Inflation factor accounting for reduced independent samples."""
        if num_cells <= 1:
            return 1.0
        filter_area_km2 = np.pi * filter_radius_km ** 2
        n_eff = max(1.0, region_area_km2 / filter_area_km2)
        scale = float(np.sqrt(num_cells / n_eff))
        return max(1.0, scale)
    
    def compute(self, shapefile_fn: str, out_dir: str="") -> pda.DataFrame:
        """Compute the scaling-factor-corrected mass balance of the source of interest.

        Parameters
        ----------
        shapefile_fn : str
            Path to the shapefile delimiting the source.
        out_dir : str, default ""
            If set, the result is also written to
            ``<out_dir>/scaling_variations.csv``.

        Returns
        -------
        pandas.DataFrame
            Time series indexed by date with the columns ``volume`` (mass change
            of the source of interest, km³), ``height`` (mean equivalent water height
            over the source, cm), ``surface`` (area of the source, km²),
            ``sigma_volume`` (km³) and ``sigma_height`` (cm).

        Raises
        ------
        ValueError
            If the shapefile holds several separate features, or if no result could
            be computed.
        """
                
        fingerprint_raw_xr = shapefile2fingerprint(shapefile_fn, get_grid(self.grace_collection_grid), proj=self.proj, verbose=self.verbose)
        
        if self.ddk_filter_level is None and self.le_ddk_filter_level is None and self.gaussian_filter_radius is None:
            parameters = infer_filter_used(self.grace_collection_grid)
            
            self.ddk_filter_level = parameters.get("ddk_filter_level", None)
            self.le_ddk_filter_level = parameters.get("le_ddk_filter_level", None)
            self.gaussian_filter_radius = parameters.get("gaussian_filter_radius", None)
            
        fingerprint_filtered_xr = apply_sh_filter2fingerprint(fingerprint_raw_xr, self.ddk_filter_level, self.le_ddk_filter_level, self.gaussian_filter_radius, lmax=self.lmax)    
        
        buffer_km = int(self.buffer) if isinstance(self.buffer, int) else 0
        if buffer_km > 0:
            shapefile_gpd = gpd.read_file(shapefile_fn).explode().reset_index(drop=True)
            interest_area_ratio_xr = shapefile2fingerprint(shapefile_gpd, get_grid(self.grace_collection_grid), buffer=buffer_km, proj=self.proj, unique=True, verbose=self.verbose)
        else:
            interest_area_ratio_xr = deepcopy(fingerprint_raw_xr)
            
        if isinstance(interest_area_ratio_xr, list):
            interest_area_ratio_xr = sum(interest_area_ratio_xr)
        if not isinstance(interest_area_ratio_xr, xr.DataArray):
            raise ValueError("Interest area fingerprint should be an xarray DataArray.")
        interest_area_full_xr = np.ceil(interest_area_ratio_xr)
                
        area_xr = get_area(self.grace_collection_grid, proj=self.proj)
        area_ratio_xr = area_xr * interest_area_ratio_xr
        area_full_xr = area_xr * interest_area_full_xr

        surface = float(area_ratio_xr.sum())
        spatial_index = (area_ratio_xr > 0)
        num_spatial_cells = int(np.count_nonzero(np.asarray(spatial_index.values)))
        region_area_km2 = float((area_xr * (spatial_index * 1.0)).sum())

        spatial_correlation_scale = 1.0
        if self.include_spatial_correlation:
            filter_radius_km = self._filter_effective_radius_km(
                self.ddk_filter_level,
                self.le_ddk_filter_level,
                self.gaussian_filter_radius,
            )
            spatial_correlation_scale = self._spatial_error_correlation_scale(
                num_spatial_cells,
                region_area_km2,
                filter_radius_km,
            )

        def _build_variations_df(scaling_factor: float) -> pda.DataFrame:
            volume_xr = (self.grace_collection_grid.data.ewh * area_ratio_xr * 1e-5).sum(dim=["lat", "lon"]) * float(scaling_factor)
            variations_df = volume_xr.to_dataframe(name="volume")

            if "sigma_ewh" in self.grace_collection_grid.data:
                sigma_xr = (self.grace_collection_grid.data.sigma_ewh * area_ratio_xr * 1e-5).sum(dim=["lat", "lon"])
                sigma_xr = sigma_xr * abs(float(scaling_factor)) * float(spatial_correlation_scale)
                sigma_df = sigma_xr.to_dataframe(name="sigma_volume")
                variations_df = pda.concat([variations_df, sigma_df], axis=1)

            return variations_df

        variations_df: pda.DataFrame | None = None
        
        match self.sf_method:
            
            case "integration":
                
                if isinstance(fingerprint_raw_xr, xr.DataArray):
                    if not isinstance(fingerprint_filtered_xr, xr.DataArray):
                        raise ValueError("Filtered fingerprint should be a DataArray for single-region scaling.")
                    a_int = (fingerprint_filtered_xr * area_ratio_xr).sum().values
                    b_int = (fingerprint_raw_xr * area_full_xr).sum().values
                                        
                    scaling_factor = b_int/a_int

                    variations_df = _build_variations_df(float(scaling_factor))
                
                elif isinstance(fingerprint_raw_xr, list):
                    raise ValueError("Scaling factor method with multiple features shapefile is currently not implemented. Work in progress...")
                    variations_df = []
                    for i in range(len(fingerprint_raw_xr)):
                        a_int = (fingerprint_filtered_xr[i] * area_ratio_xr).sum()
                        b_int = (fingerprint_raw_xr[i] * area_full_xr).sum()
                        
                        scaling_factor = b_int/a_int
                        
                        _ = (grace_collection_grid.data * area_ratio_xr * 1e-5).to_dataframe(name="volume") * scaling_factor
                        
                
            case "least square":
                
                if isinstance(fingerprint_raw_xr, xr.DataArray):
                    if not isinstance(fingerprint_filtered_xr, xr.DataArray):
                        raise ValueError("Filtered fingerprint should be a DataArray for single-region scaling.")
                    interest_area_df = ((abs(interest_area_ratio_xr) > 0).to_dataframe(name="mask") * 1.0)
                    interest_area_index = interest_area_df.query("mask == 1").index
                    
                    A = fingerprint_filtered_xr.to_dataframe(name="ewh").loc[interest_area_index].values
                    B = (fingerprint_raw_xr.to_dataframe(name="ewh").loc[interest_area_index].values > 0) * 1.0
                    P = np.diag(area_ratio_xr.to_dataframe(name="area").loc[interest_area_index].values.flatten())
                    P = P / P.sum()
                    
                    K = A.T @ P @ A
                    N = A.T @ P @ B
                    
                    X = np.linalg.inv(K) @ N
                    scaling_factor = X[0,0]

                    variations_df = _build_variations_df(float(scaling_factor))
                
                elif isinstance(fingerprint_raw_xr, list):
                    raise ValueError("Scaling factor method with multiple features shapefile is currently not implemented. Work in progress...")
 
        if variations_df is None:
            raise ValueError("No variations could be computed for the provided inputs.")

        cte_volume2height = 1e5 / surface
        variations_df['height'] = variations_df['volume'] * cte_volume2height
        if 'sigma_volume' in variations_df.columns:
            variations_df['sigma_height'] = variations_df['sigma_volume'] * cte_volume2height
        variations_df['surface'] = surface
                
        if out_dir: 
            variations_df.to_csv(os.path.join(out_dir, "scaling_variations.csv"))
            
        
        return variations_df

    def get_parameters_dict(self) -> dict[str, Any]:
        """Return the tunable parameters.

        Returns
        -------
        dict
            ``sf_method``, ``ddk_filter_level``, ``le_ddk_filter_level``,
            ``gaussian_filter_radius``, ``lmax`` and ``include_spatial_correlation``.
        """
        return {
            "sf_method": self.sf_method,
            "ddk_filter_level": self.ddk_filter_level,
            "le_ddk_filter_level": self.le_ddk_filter_level,
            "gaussian_filter_radius": self.gaussian_filter_radius,
            "lmax": self.lmax,
            "include_spatial_correlation": self.include_spatial_correlation,
        }
    
    def get_parameters_str(self) -> str:
        """Return a short description of the parameters.

        Returns
        -------
        str
            Text starting with ``", "``.
        """
        return f", SF={self.sf_method}, Spatial corr={self.include_spatial_correlation}"
    
    def set_parameters(self, parameters_dict:dict[str,Any]) -> None:
        """Update the tunable parameters.

        Parameters
        ----------
        parameters_dict : dict
            Any of the keys returned by :meth:`get_parameters_dict`.
        """
        if 'sf_method' in parameters_dict.keys():
            self.sf_method = parameters_dict['sf_method']
        if 'ddk_filter_level' in parameters_dict.keys():
            self.ddk_filter_level = parameters_dict['ddk_filter_level']
        if 'le_ddk_filter_level' in parameters_dict.keys():
            self.le_ddk_filter_level = parameters_dict['le_ddk_filter_level']
        if 'gaussian_filter_radius' in parameters_dict.keys():
            self.gaussian_filter_radius = parameters_dict['gaussian_filter_radius']
        if 'lmax' in parameters_dict.keys():
            self.lmax = parameters_dict['lmax']
        if 'include_spatial_correlation' in parameters_dict.keys():
            self.include_spatial_correlation = bool(parameters_dict['include_spatial_correlation'])
