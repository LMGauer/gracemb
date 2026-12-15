"""Direct integration of the filtered signal over the source (no leakage correction)."""

import os
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pda
from gracetbox import GRACECollectionGrid

from .method import Method
from .utils import get_area, get_grid, infer_filter_used, shapefile2fingerprint


class IntegrationMethod(Method):
    """Direct integration of the filtered signal over the source of interest.

    The equivalent water height is summed over the cells covering the source,
    weighted by their area and by the fraction of each cell covered by the source
    (or by the full area of every cell touching the source with ``full_cell``,
    as usually done for mascon solutions). No leakage correction is applied: the
    result is attenuated by outward leakage and biased by inward leakage.

    Parameters
    ----------
    grace_collection_grid : gracetbox.GRACECollectionGrid
        Gridded GRACE / GRACE-FO solutions.
    buffer : int, default 300
        Buffer in km added around the source before integration.
    full_cell : bool, default False
        If True, count every cell touching the source with its full area.
    proj : str, default "EPSG:6933"
        Equal-area projection used for buffers and cell areas.
    store_steps : bool, default False
        Not used by this method.
    verbose : bool, default False
        If True, print progress information.

    Attributes
    ----------
    include_spatial_correlation : bool
        If True, inflate the uncertainty to account for GRACE / GRACE-FO errors
        correlated over the filter footprint. False by default.
    """
    
    name: str = "Integration"
    
    def __init__(self, grace_collection_grid: GRACECollectionGrid, buffer:int=300, full_cell:bool=False, proj:str="EPSG:6933", store_steps:bool=False, verbose:bool=False) -> None:
        
        self.full_cell:bool = full_cell
        # Physical uncertainty options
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
        """Integrate the equivalent water height over the source of interest.

        Parameters
        ----------
        shapefile_fn : str
            Path to the shapefile delimiting the source.
        out_dir : str, default ""
            If set, the result is also written to
            ``<out_dir>/integration_variations.csv``.

        Returns
        -------
        pandas.DataFrame
            Time series indexed by date with the columns ``volume`` (mass change
            of the source of interest, km³), ``height`` (mean equivalent water height
            over the source, cm), ``surface`` (area of the source, km²),
            ``sigma_volume`` (km³) and ``sigma_height`` (cm).
        """
                    
        shapefile_gpd = gpd.read_file(shapefile_fn).explode().reset_index(drop=True)
        buffer_km = int(self.buffer) if isinstance(self.buffer, int) else 0
        fingerprint_raw_xr = shapefile2fingerprint(shapefile_gpd, get_grid(self.grace_collection_grid), proj=self.proj, buffer=buffer_km, unique=True, verbose=self.verbose)
        if isinstance(fingerprint_raw_xr, list):
            fingerprint_raw_xr = sum(fingerprint_raw_xr)
        
        area_xr = get_area(self.grace_collection_grid, proj=self.proj)
        if self.full_cell:
            area_ratio_xr = area_xr * ( fingerprint_raw_xr > 0 ) * 1.0
        else:
            area_ratio_xr = area_xr * fingerprint_raw_xr
        surface = float(area_ratio_xr.sum())

        # Number of cells used by integration and equivalent region area.
        spatial_index = (area_ratio_xr > 0)
        num_spatial_cells = int(np.count_nonzero(np.asarray(spatial_index.values)))
        region_area_km2 = float((area_xr * (spatial_index * 1.0)).sum())

        spatial_correlation_scale = 1.0
        if self.include_spatial_correlation:
            parameters = infer_filter_used(self.grace_collection_grid)
            filter_radius_km = self._filter_effective_radius_km(
                parameters.get("ddk_filter_level", None),
                parameters.get("le_ddk_filter_level", None),
                parameters.get("gaussian_filter_radius", None),
            )
            spatial_correlation_scale = self._spatial_error_correlation_scale(
                num_spatial_cells,
                region_area_km2,
                filter_radius_km,
            )
        
        variations_df = (self.grace_collection_grid.data.ewh * area_ratio_xr * 1e-5).sum(dim=["lat", "lon"]).to_dataframe(name="volume")         # Volume variation in km3
        variations_df['height'] = variations_df['volume'] * 1e5 / surface    # Height variation in cm
        variations_df['surface'] = surface                                                                                              # Surface in km2
        
        # Linear aggregation of cell-wise uncertainty contributions.
        sigma_volume_xr = (self.grace_collection_grid.data.sigma_ewh * area_ratio_xr * 1e-5).sum(dim=["lat", "lon"])
        sigma_volume_xr = sigma_volume_xr * float(spatial_correlation_scale)

        sigma_variations_df = sigma_volume_xr.to_dataframe(name="sigma_volume")

        sigma_variations_df['sigma_height'] = sigma_variations_df['sigma_volume'] * 1e5 / surface    # Height variation in cm
        
        variations_df = pda.concat([variations_df, sigma_variations_df], axis=1).sort_index()
        
        if out_dir:
            variations_df.to_csv(os.path.join(out_dir, "integration_variations.csv"))
        
        return variations_df.sort_index()
    
    def get_parameters_dict(self) -> dict[str, Any]:
        """Return the tunable parameters (``include_spatial_correlation``).

        Returns
        -------
        dict
            Parameter names and values.
        """
        return {
            "include_spatial_correlation": self.include_spatial_correlation,
        }
    
    def get_parameters_str(self) -> str:
        """Return a short description of the parameters.

        Returns
        -------
        str
            Text starting with ``", "``.
        """
        return f", Spatial corr={self.include_spatial_correlation}"
    
    def set_parameters(self, parameters_dict: dict[str, Any]) -> None:
        """Update the tunable parameters.

        Parameters
        ----------
        parameters_dict : dict
            Accepted key: ``include_spatial_correlation``.
        """
        if 'include_spatial_correlation' in parameters_dict.keys():
            self.include_spatial_correlation = bool(parameters_dict['include_spatial_correlation'])

