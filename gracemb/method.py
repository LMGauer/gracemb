"""Abstract base class shared by all mass-balance methods."""

from abc import ABC, abstractmethod
from typing import Any

import pandas as pda
from gracetbox import GRACECollectionGrid


class Method(ABC):
    """Abstract base class of the mass-balance methods.

    Parameters
    ----------
    grace_collection_grid : gracetbox.GRACECollectionGrid
        Gridded GRACE / GRACE-FO solutions, with ``ewh`` and ``sigma_ewh``
        variables in cm.
    buffer : int or None, default 300
        Buffer distance in km around the source of interest used by the method.
    proj : str, default "EPSG:6933"
        Equal-area projection used for buffers and cell areas.
    store_steps : bool, default False
        If True, intermediate products are written to the output directory.
    verbose : bool, default False
        If True, print progress information.

    Attributes
    ----------
    name : str
        Human-readable name of the method.
    """
    
    name: str
    
    def __init__(self, grace_collection_grid: GRACECollectionGrid, buffer:int|None=300, proj:str="EPSG:6933", store_steps:bool=False, verbose:bool=False) -> None:
        
        self.grace_collection_grid: GRACECollectionGrid = grace_collection_grid
        self.buffer: int|None = buffer
        self.proj: str = proj
        self.store_steps: bool = store_steps
        self.verbose = verbose
        
        super().__init__()
    
    def __str__(self) -> str:
        """Return the name of the method."""
        return self.name
    
    @abstractmethod
    def compute(self, shapefile_fn: str) -> pda.DataFrame:
        """Compute the mass-balance time series of a region.

        Parameters
        ----------
        shapefile_fn : str
            Path to the shapefile delimiting the region.

        Returns
        -------
        pandas.DataFrame
            Time series indexed by date.
        """
        pass
    
    @abstractmethod
    def get_parameters_dict(self) -> dict[str, Any]:
        """Return the tunable parameters of the method.

        Returns
        -------
        dict
            Parameter names and values, accepted by :meth:`set_parameters`.
        """
        pass
    
    @abstractmethod
    def get_parameters_str(self) -> str:
        """Return a short description of the parameters, used in computation names.

        Returns
        -------
        str
            Text starting with ``", "``.
        """
        pass
    
    @abstractmethod
    def set_parameters(self, parameters_dict:dict[str,Any]) -> None:
        """Update the tunable parameters of the method.

        Parameters
        ----------
        parameters_dict : dict
            Parameter names and values; unknown keys are ignored.
        """
        pass
    
    