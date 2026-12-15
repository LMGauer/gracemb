"""Geometry helpers: grids, cell areas, unity synthetic signals and their filtering."""

import logging
import re
from copy import deepcopy

import antimeridian
import geopandas as gpd
import numpy as np
import pandas as pda
import xarray as xr
from gracetbox import GRACECollection, GRACECollectionGrid
from gracetbox.grid import grid360to180
from gracetbox.processing.filter.filter_ddk import _pool_apply_ddk_filter
from gracetbox.processing.filter.filter_le import _core_apply_le_filter
from gracetbox.processing.filter.filter_gaussian import _core_apply_gaussian_filter
from gracetbox.sh.conversion import ewh_grid2ewh_sh, ewh_sh2ewh_grid
from shapely import STRtree, box
from shapely.geometry import shape
from tqdm.autonotebook import tqdm


def shapefile2fingerprint(shapefile: str|gpd.GeoDataFrame, grid_gpd: gpd.GeoDataFrame|GRACECollectionGrid|xr.DataArray|xr.Dataset, buffer:int=0, proj: str|int="EPSG:6933", unique:bool=False, verbose:bool=True) -> xr.DataArray|list[xr.DataArray]:
    """Compute the unity synthetic signal :math:`H_1` of a source.

    Each grid cell receives the fraction of its area covered by the source: 1
    for a cell fully inside the source, 0 outside it, and in between on the edges
    of the source. Areas are computed in the ``proj`` projection.

    Parameters
    ----------
    shapefile : str or geopandas.GeoDataFrame or geopandas.GeoSeries
        Path to the shapefile, or the geometries of the source.
    grid_gpd : geopandas.GeoDataFrame or gracetbox.GRACECollectionGrid or xarray.DataArray or xarray.Dataset
        Grid cells, as returned by :func:`get_grid`, or a gridded object to
        build them from.
    buffer : int, default 0
        Buffer distance in km applied to the geometries.
    proj : str or int, default "EPSG:6933"
        Projection used for buffering and area computation; its unit must be
        metric.
    unique : bool, default False
        If True, merge all the features into a single source.
    verbose : bool, default True
        If True, show a progress bar and warnings.

    Returns
    -------
    xarray.DataArray or list of xarray.DataArray
        :math:`H_1` on ``lat`` / ``lon`` coordinates; a list with one signal per
        feature when the shapefile holds several features and ``unique`` is
        False.

    Raises
    ------
    ValueError
        If the shapefile is empty.
    """
        
    if isinstance(shapefile, str):
        shapefile_gpd = gpd.read_file(shapefile, engine="pyogrio")
    elif isinstance(shapefile, gpd.GeoDataFrame):
        shapefile_gpd = shapefile
    elif isinstance(shapefile, gpd.GeoSeries):
        shapefile_gpd = gpd.GeoDataFrame(geometry=shapefile)
        
    if isinstance(grid_gpd, GRACECollectionGrid):
        grid_gpd = get_grid(grid_gpd)
    if isinstance(grid_gpd, (xr.DataArray, xr.Dataset)):
        grid_gpd = get_grid(grid_gpd)
        
    if shapefile_gpd.shape[0] == 0:
        raise ValueError("Empty shapefile provided.")
    elif shapefile_gpd.shape[0] > 100:
        logging.warning("Warning: Large shapefile provided. This may take a while to process.")
        
    if shapefile_gpd.crs != 4326:
        shapefile_gpd = shapefile_gpd.to_crs("EPSG:4326")
            
    if buffer > 0:
        geometry = shapefile_gpd['geometry'].to_crs(proj).buffer(buffer*1e3).to_crs("EPSG:4326")
        shapefile_gpd = shapefile_gpd.set_geometry([shape(antimeridian.fix_shape(geom)) for geom in geometry], crs="EPSG:4326")         # Allow to fix antimeridian crossing

    if unique:
        if (shapefile_gpd['geometry'].is_valid.values*1.0).sum() < shapefile_gpd.shape[0]:
            if verbose: print("Warning: Invalid geometries detected. Attempting to fix...")
            shapefile_gpd['geometry'] = shapefile_gpd.buffer(0)
        shapefile_gpd = shapefile_gpd.dissolve()
    
    # Check and fix invalid geometries once BEFORE the loop
    if (shapefile_gpd['geometry'].is_valid.values*1.0).sum() < shapefile_gpd.shape[0]:
        if verbose: print("Warning: Invalid geometries detected. Attempting to fix...")
        shapefile_gpd['geometry'] = shapefile_gpd['geometry'].buffer(0)
        
    tree = STRtree(grid_gpd.geometry.values)
    
    # Compute area once for the whole grid
    grid_gpd['area'] = grid_gpd.to_crs(proj).area
    grid_gpd['ratio'] = 0.0

    fingerprint_xr_list = []
    for _, row in tqdm(shapefile_gpd.iterrows(), total=shapefile_gpd.shape[0], desc="Computing fingerprint", disable=(not verbose)):
        # Fraction of each grid cell covered by the source feature
        r_geom = row.geometry

        # Spatial pre-filtering: keep only intersecting candidates
        candidate_indices = tree.query(r_geom, predicate='intersects')
        grid_candidates = grid_gpd.iloc[candidate_indices]

        grid_clip_gpd = gpd.clip(grid_candidates, r_geom)
        grid_clip_gpd['area'] = grid_clip_gpd.to_crs(proj).area

        grid_gpd['ratio'] = 0.0
        grid_gpd.loc[grid_clip_gpd.index, 'ratio'] = grid_clip_gpd['area'] / grid_gpd.loc[grid_clip_gpd.index, 'area']
        fingerprint_xr = grid_gpd.loc[:, ['ratio']].to_xarray().sortby('lon', ascending=True).sortby('lat', ascending=False).ratio
        fingerprint_xr_list.append(fingerprint_xr)
    
    if len(fingerprint_xr_list) == 1:
        return fingerprint_xr_list[0]
    else:
        return fingerprint_xr_list

def apply_sh_filter2fingerprint(fingerprint_xr: xr.DataArray|list[xr.DataArray], ddk_filter_level: int|None=None, le_ddk_filter_level: int|None=None, gaussian_filter_radius: int|None=None, lmax: int|None=None) -> xr.DataArray|list[xr.DataArray]:
    """Filter a unity synthetic signal like the GRACE / GRACE-FO solution.

    Computes :math:`F(H_1)`, which simulates leakage: the signal is converted to
    spherical harmonics, filtered with the requested DDK, Lobe-Edge (LE) or
    Gaussian filters, truncated at ``lmax``, and converted back to the same grid.

    Parameters
    ----------
    fingerprint_xr : xarray.DataArray or list of xarray.DataArray
        Unity synthetic signal(s) on a regular grid.
    ddk_filter_level : int or None, optional
        DDK filter level; not applied when None.
    le_ddk_filter_level : int or None, optional
        LE filter level; not applied when None.
    gaussian_filter_radius : int or None, optional
        Gaussian filter radius in km; only applied when no LE filter is given.
    lmax : int or None, optional
        Maximum spherical-harmonic degree kept; all degrees when None.

    Returns
    -------
    xarray.DataArray or list of xarray.DataArray
        The filtered signal(s) on the input grid.

    Notes
    -----
    If ``ddk_filter_level`` and ``le_ddk_filter_level`` are both given and
    differ, both filters are applied in sequence and a warning is printed.
    """
    
    if isinstance(fingerprint_xr, list):
        return [apply_sh_filter2fingerprint(fingerprint, ddk_filter_level, le_ddk_filter_level, gaussian_filter_radius, lmax) for fingerprint in fingerprint_xr]

    else:
        lat_min, lat_max = float(fingerprint_xr.lat.min()), float(fingerprint_xr.lat.max())
        lon_min, lon_max = float(fingerprint_xr.lon.min()), float(fingerprint_xr.lon.max())
        interval = min( (lat_max - lat_min) / (fingerprint_xr.lat.shape[0] - 1), (lon_max - lon_min) / (fingerprint_xr.lon.shape[0] - 1) )
        
        fingerprint_xr = fingerprint_xr.rename("ewh")
        
        fingerprint_sh = ewh_grid2ewh_sh(fingerprint_xr)
        fingerprint_sh_filtered = deepcopy(fingerprint_sh)
        
        if ddk_filter_level is not None:
            fingerprint_sh_filtered = _pool_apply_ddk_filter(fingerprint_sh_filtered, ddk_filter_level, n_mc=0)
            
        if le_ddk_filter_level is not None:
            if ddk_filter_level != le_ddk_filter_level:
                print(f"Warning: {ddk_filter_level=:} while {le_ddk_filter_level=:}. Applying both filters.")
            fingerprint_sh_filtered = _core_apply_le_filter(fingerprint_sh_filtered, le_ddk_filter_level)
            
        elif gaussian_filter_radius is not None:
            fingerprint_sh_filtered = _core_apply_gaussian_filter(fingerprint_sh_filtered, gaussian_filter_radius, lmax=lmax)
            
        if lmax is not None:
            fingerprint_sh_filtered = fingerprint_sh_filtered.query('degree <= @lmax')
            
                
        fingerprint_sh_filtered = fingerprint_sh_filtered.fillna(0)
        fingerprint_filtered_xr = ewh_sh2ewh_grid(fingerprint_sh_filtered, interval=interval, lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max, method='none').ewh
        return fingerprint_filtered_xr

def infer_filter_used(grace_collection: GRACECollection, verbose:bool=False) -> dict[str, int]:
    """Infer the filters applied to a collection from its processing steps.

    Parameters
    ----------
    grace_collection : gracetbox.GRACECollection
        Collection whose ``processing`` list is parsed.
    verbose : bool, default False
        If True, print the inferred values.

    Returns
    -------
    dict
        Inferred values among ``ddk_filter_level``, ``le_ddk_filter_level``
        and ``gaussian_filter_radius``. When several values are found, the
        smallest filter level and the largest Gaussian radius are kept.

    Examples
    --------
    >>> collection.processing = ["DDK7 filtered", "LE (DDK7) filtered"]  # doctest: +SKIP
    >>> infer_filter_used(collection)  # doctest: +SKIP
    {'ddk_filter_level': 7, 'le_ddk_filter_level': 7}
    """
    step_list = []
    to_sort = grace_collection.processing[:]
    while len(to_sort) != 0:
        
        if isinstance(to_sort[0], str):
            step_list.append(to_sort.pop(0))
            
        elif isinstance(to_sort[0], list):
            to_sort += to_sort.pop(0)
            
        elif isinstance(to_sort[0], dict):
            to_sort += list(to_sort.pop(0).values())
    
    ddk_filter_level_list = []
    le_ddk_filter_level_list = []
    gaussian_filter_radius_list = []
    for step in step_list:
        level = re.match(r"DDK(\d) filtered", step)
        if level:
            ddk_filter_level_list.append(int(level.groups()[0]))
        
        level = re.match(r"LE \(DDK(\d)\) filtered", step)
        if level:
            le_ddk_filter_level_list.append(int(level.groups()[0]))
        
        radius = re.match(r"Gaussian filtered \(r=(\d+)\)", step)
        if radius:
            gaussian_filter_radius_list.append(int(radius.groups()[0]))
        
    infer_parameters = {}
    if len(ddk_filter_level_list) == 1:
        infer_parameters['ddk_filter_level'] = ddk_filter_level_list[0]
    elif len(ddk_filter_level_list) > 1:
        if len(list(set(ddk_filter_level_list))) > 1:
            ddk_filter_level_str = ", ".join(list(sorted(list(set(ddk_filter_level_list)))))
            print(f"Various DDK filter levels have been used: {ddk_filter_level_str}. Minimum value will be used.")
        infer_parameters['ddk_filter_level'] = min(ddk_filter_level_list)
    if 'ddk_filter_level' in infer_parameters.keys() and verbose:
        print(f"Inferred DDK filter level: {infer_parameters['ddk_filter_level']}")
        
    if len(le_ddk_filter_level_list) == 1: 
        infer_parameters['le_ddk_filter_level'] = le_ddk_filter_level_list[0]
    elif len(le_ddk_filter_level_list) > 1:
        if len(list(set(le_ddk_filter_level_list))) > 1:
            le_ddk_filter_level_str = ", ".join(list(sorted(list(set(le_ddk_filter_level_list)))))
            print(f"Various LE DDK filter levels have been used: {le_ddk_filter_level_str}. Minimum value will be used.")
        infer_parameters['le_ddk_filter_level'] = min(le_ddk_filter_level_list)
    if 'le_ddk_filter_level' in infer_parameters.keys() and verbose:
        print(f"Inferred LE DDK filter level: {infer_parameters['le_ddk_filter_level']}")
        
    if len(gaussian_filter_radius_list) == 1: 
        infer_parameters['gaussian_filter_radius'] = gaussian_filter_radius_list[0]
    elif len(gaussian_filter_radius_list) > 1:
        if len(list(set(gaussian_filter_radius_list))) > 1:
            gaussian_filter_radius_str = ", ".join(list(sorted(list(set(gaussian_filter_radius_list)))))
            print(f"Various Gaussian filter radii have been used: {gaussian_filter_radius_str}. Maximum value will be used.")
        infer_parameters['gaussian_filter_radius'] = max(gaussian_filter_radius_list)
    if 'gaussian_filter_radius' in infer_parameters.keys() and verbose:
        print(f"Inferred Gaussian filter radius: {infer_parameters['gaussian_filter_radius']}")
        
    return infer_parameters

def get_grid(grace_collection_grid: GRACECollectionGrid|xr.DataArray|xr.Dataset) -> gpd.GeoDataFrame:
    """Return the cells of a regular grid as polygons.

    Parameters
    ----------
    grace_collection_grid : gracetbox.GRACECollectionGrid or xarray.DataArray or xarray.Dataset
        Gridded object providing the ``lat`` / ``lon`` coordinates. Any other
        value gives a global 1° grid.

    Returns
    -------
    geopandas.GeoDataFrame
        One polygon per cell, indexed by ``(lat, lon)``, in EPSG:4326.
    """
    data_xr = None
    if isinstance(grace_collection_grid, (xr.DataArray, xr.Dataset)):
        data_xr = deepcopy(grace_collection_grid)
    elif isinstance(grace_collection_grid, GRACECollectionGrid):
        data_xr = grace_collection_grid.data
    
    if data_xr is not None:
        data_xr = grid360to180(data_xr)
        lat_list = list(sorted(list(set(data_xr.lat.values))))
        lon_list = list(sorted(list(set(data_xr.lon.values))))
        
        grid_gpd = get_grid_from_lat_lon_list(lat_list, lon_list)
        
    else:
        lat_list = list(range(-90, 90))
        lon_list = list(range(-180, 180))
        
        grid_gpd = get_grid_from_lat_lon_list(lat_list, lon_list)
    
    return grid_gpd

def get_grid_from_lat_lon_list(lat_list, lon_list):
    """Build the cell polygons of a regular grid from its centre coordinates.

    Parameters
    ----------
    lat_list, lon_list : list of float
        Sorted, regularly spaced cell-centre latitudes and longitudes.

    Returns
    -------
    geopandas.GeoDataFrame
        One polygon per cell, indexed by ``(lat, lon)``, with the cell bounds
        in the ``left``, ``top``, ``right`` and ``bottom`` columns, in
        EPSG:4326.
    """
    
    half_d_lat = (lat_list[1] - lat_list[0]) / 2                   # Assuming the grid is regular
    half_d_lon = (lon_list[1] - lon_list[0]) / 2                   # Assuming the grid is regular
    
    # Vectorization with NumPy
    lat_array = np.asarray(lat_list)
    lon_array = np.asarray(lon_list)
    
    # Create mesh grids for all points at once
    lons_mesh, lats_mesh = np.meshgrid(lon_array, lat_array)
    
    lat_min = lats_mesh - half_d_lat
    lat_max = lats_mesh + half_d_lat
    lon_min = lons_mesh - half_d_lon
    lon_max = lons_mesh + half_d_lon
    
    # Flatten grids
    lats_flat = lats_mesh.ravel()
    lons_flat = lons_mesh.ravel()
    lat_min_flat = lat_min.ravel()
    lat_max_flat = lat_max.ravel()
    lon_min_flat = lon_min.ravel()
    lon_max_flat = lon_max.ravel()
    
    # Vectorize box creation with shapely.box()
    pixel_list = box(lon_min_flat, lat_min_flat, lon_max_flat, lat_max_flat)
    
    # Create data with NumPy (faster than list comprehension)
    data = np.column_stack([lon_min_flat, lat_max_flat, lon_max_flat, lat_min_flat, lons_flat, lats_flat])
    
    # Create the MultiIndex directly
    multi_index = pda.MultiIndex.from_arrays([lats_flat, lons_flat], names=['lat', 'lon'])
    
    grid_gpd = gpd.GeoDataFrame(
        data,
        columns=["left", "top", "right", "bottom", "lon", "lat"],
        geometry=pixel_list,
        index=multi_index,
        crs="EPSG:4326"
    ).sort_index()
            
    return grid_gpd

def get_area(grace_collection_grid: GRACECollectionGrid, grid_gpd: gpd.GeoDataFrame|None=None, proj:str|int=6933) -> xr.DataArray:
    """Compute the area of the cells of a grid.

    Parameters
    ----------
    grace_collection_grid : gracetbox.GRACECollectionGrid
        Gridded object defining the grid; ignored when ``grid_gpd`` is given.
    grid_gpd : geopandas.GeoDataFrame or None, optional
        Grid cells as returned by :func:`get_grid`.
    proj : str or int, default 6933
        Equal-area projection used to compute the areas.

    Returns
    -------
    xarray.DataArray
        Area of each cell in km².
    """
    if grid_gpd is None:
        grid_gpd = get_grid(grace_collection_grid)
        
    grid_gpd['area'] = grid_gpd.to_crs(proj).area * 1e-6  # Convert to km²
    
    area_xr = grid_gpd[['area']].to_xarray().sortby('lon', ascending=True).sortby('lat', ascending=False)
    
    return area_xr.area.fillna(0)

def get_shapefile_bounding_box(shapefile_fn: str|gpd.GeoDataFrame) -> dict[str, float]:
    """Return the bounding box of a shapefile in EPSG:4326.

    Parameters
    ----------
    shapefile_fn : str or geopandas.GeoDataFrame
        Path to the shapefile, or the geometries.

    Returns
    -------
    dict
        ``lon_min``, ``lat_min``, ``lon_max`` and ``lat_max`` in degrees.
    """
    
    if isinstance(shapefile_fn, str):
        shapefile_gpd = gpd.read_file(shapefile_fn, engine="pyogrio")
    elif isinstance(shapefile_fn, gpd.GeoDataFrame):
        shapefile_gpd = shapefile_fn
        
    if shapefile_gpd.crs != "EPSG:4326":
        shapefile_gpd = shapefile_gpd.to_crs("EPSG:4326")
    
    bbox_dict = {
        "lon_min": float(shapefile_gpd.total_bounds[0]),
        "lat_min": float(shapefile_gpd.total_bounds[1]),
        "lon_max": float(shapefile_gpd.total_bounds[2]),
        "lat_max": float(shapefile_gpd.total_bounds[3])
    }
    return bbox_dict

def get_region_extent(shapefile_fn:str|gpd.GeoDataFrame, s_ext:float=1.5) -> list[float]:
    """Return a map extent around a shapefile.

    The bounding box is enlarged by ``s_ext`` times its size on each side and
    clipped to the globe.

    Parameters
    ----------
    shapefile_fn : str or geopandas.GeoDataFrame
        Path to the shapefile, or the geometries.
    s_ext : float, default 1.5
        Enlargement factor relative to the size of the bounding box.

    Returns
    -------
    list of float
        ``[lon_min, lon_max, lat_min, lat_max]`` in degrees.
    """
    
    bbox = get_shapefile_bounding_box(shapefile_fn)

    d_lon = bbox['lon_max'] - bbox['lon_min']
    d_lat = bbox['lat_max'] - bbox['lat_min']

    lon_min = max(-180, bbox['lon_min'] - d_lon * s_ext)
    lon_max = min(180, bbox['lon_max'] + d_lon * s_ext)
    lat_min = max(-90, bbox['lat_min'] - d_lat * s_ext)
    lat_max = min(90, bbox['lat_max'] + d_lat * s_ext)
    region = [lon_min, lon_max, lat_min, lat_max]
    
    return region