"""A complete mass-balance computation: GRACE solution, corrections and method."""

import os
from typing import Any

import pandas as pda
from gracetbox import GRACECollectionGrid
from gracetbox.correction import correct_for_gia

from .method import Method


class Compute():
    """A mass-balance computation and its result.

    Groups a GRACE / GRACE-FO solution, optional dealiasing and GIA corrections,
    a :class:`~gracemb.Method` and its parameters. :meth:`launch` applies the
    corrections, removes the temporal mean and runs the method.

    Attributes
    ----------
    solution : gracetbox.GRACECollectionGrid
        Gridded GRACE / GRACE-FO solution.
    dealiasing_correction : gracetbox.GRACECollectionGrid
        AOD1B dealiasing product (GAB) added back to the solution; empty for none.
    gia_correction : str
        GIA model file name; the model author (Wahr, Caron or Peltier) is
        inferred from it. Empty string for no correction.
    load_correction : str
        Load correction label; only used in :meth:`get_name`.
    method : Method or None
        Mass-balance method.
    method_parameters : dict
        Keyword arguments passed to ``method.compute``.
    results : pandas.DataFrame
        Result of the last :meth:`launch`.
    """

    def __init__(self) -> None:
        self.id = id(self)
        self.solution: GRACECollectionGrid = GRACECollectionGrid()
        
        self.dealiasing_correction: GRACECollectionGrid = GRACECollectionGrid()
        self.gia_correction: str = ""
        self.load_correction: str = ""
        
        self.method: Method | None = None
        
        self.method_parameters: dict[str, Any] = {}
        
        self.results: pda.DataFrame = pda.DataFrame()

    def __str__(self) -> str:
        """Return one line per attribute."""
        desc_str = ""
        
        for key, value in self.__dict__.items():
            desc_str += f"{key:>25} : {value}\n"
        desc_str += "\n"
        return desc_str
    
    def set_parameters(self, solution: GRACECollectionGrid, gia_correction: str, load_correction: str, method: Method, method_parameters: dict[str, Any]) -> None:
        """Set the parameters of the computation.

        Parameters
        ----------
        solution : gracetbox.GRACECollectionGrid
            Gridded GRACE / GRACE-FO solution.
        gia_correction : str
            GIA correction to apply; empty string for no correction.
        load_correction : str
            Load correction to apply; empty string for no correction.
        method : Method
            Method used for the computation.
        method_parameters : dict
            Parameters of the method; see the documentation of the chosen method.
        """
        self.__setattr__("solution", solution)
        self.__setattr__("gia_correction", gia_correction)
        self.__setattr__("load_correction", load_correction)
        self.__setattr__("method", method)
        self.__setattr__("method_parameters", method_parameters)
    
    def get_name(self) -> str:
        """Build a descriptive name for the computation.

        Returns
        -------
        str
            Name including the solution, the dealiasing, GIA and load corrections,
            the method, the area, the buffer and the method parameters.

        Raises
        ------
        RuntimeError
            If no method has been set.
        """
        
        if self.method is None:
            raise RuntimeError("Compute.method is not set; call set_parameters() first.")

        name = f"{self.solution.name} - "
        if self.dealiasing_correction:
            name += f"{self.dealiasing_correction.type}={self.dealiasing_correction.name}, "
        if self.gia_correction:
            gia_name = " ".join(os.path.basename(self.gia_correction).split("_")[3:-2])
            name += f"GIA={gia_name}, "
        
        name += f"LOAD={self.load_correction} - {self.method.name} -> "
        if not self.method_parameters['shapefile_fn'] or self.method_parameters['shapefile_fn']=='None':
            name += f"Area=???"
        else:
            name += f"Area={os.path.basename(self.method_parameters['shapefile_fn']).replace('.shp','').replace('_',' ')}"
            
        name += f", Buffer={self.method_parameters['buffer']}km"
        name += self.method.get_parameters_str()
        return name
    
    def launch(self) -> None:
        """Run the computation and store the result in :attr:`results`.

        Works on a copy of :attr:`solution`: adds the dealiasing correction,
        applies the GIA correction and removes the temporal mean. The corrected
        solution is given to :attr:`method`, which is then run with
        :attr:`method_parameters`.

        Raises
        ------
        RuntimeError
            If no method has been set.
        """
        if self.method is None:
            raise RuntimeError("Compute.method is not set; call set_parameters() first.")

        grace_collection_grid = self.solution.copy()
        
        # An empty GRACECollectionGrid (the default) has no `data`: no dealiasing correction
        if getattr(self.dealiasing_correction, "data", None) is not None:
            grace_collection_grid += self.dealiasing_correction
        
        if self.gia_correction is not None and self.gia_correction:
            if "wahr" in self.gia_correction.lower():
                gia_correction_author = "WAHR"
            elif "caron" in self.gia_correction.lower():
                gia_correction_author = "CARON"
            elif "peltier" in self.gia_correction.lower():
                gia_correction_author = "PELTIER"
            else:
                gia_correction_author = "PELTIER"
                
            grace_collection_grid = correct_for_gia(grace_collection_grid, gia_model=gia_correction_author)
            
        grace_collection_grid.remove_mean()
        
        self.method.grace_collection_grid = grace_collection_grid
        self.results = self.method.compute(**self.method_parameters)