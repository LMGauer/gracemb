Quick start
===========

gracemb works on a :class:`gracetbox.GRACECollectionGrid`: a time series of
equivalent water height (EWH) grids (``ewh``) with their 1σ uncertainties
(``sigma_ewh``), in cm. Such a collection is produced with gracetbox (from
Level-2 spherical harmonics) or read from a pickle saved by gracetbox.

The source of interest is given by a shapefile, in any coordinate reference
system.

.. code-block:: python

   from gracetbox import GRACECollectionGrid
   from gracemb import MILLSMethod

   grace = GRACECollectionGrid().read_pickle("GRACE(-FO)_MSSA.pkl")

   method = MILLSMethod(grace_collection_grid=grace, buffer=300)
   mass_balance = method.compute("Kerguelen.shp")

   mass_balance.to_csv("kerguelen_mass_balance.csv")

``compute`` returns a :class:`pandas.DataFrame` indexed by date:

.. list-table::
   :header-rows: 1

   * - Column
     - Unit
     - Description
   * - ``volume``
     - km³
     - Volume (mass) variation of the source
   * - ``height``
     - cm
     - Equivalent water height averaged over the source
   * - ``surface``
     - km²
     - Area of the source
   * - ``sigma_volume``, ``sigma_height``
     - km³, cm
     - Uncertainties (provisional, see :doc:`methods`)

The filters applied to the GRACE / GRACE-FO solution (DDK, Lobe-Edge,
Gaussian) are inferred from its processing history. They can also be given explicitly,
e.g. ``MILLSMethod(grace, ddk_filter_level=7, le_ddk_filter_level=7)``.

To save the intermediate products (unity synthetic signal :math:`H_1`, its
filtered version :math:`F(H_1)`, adjustment area, CSV result), pass an output
directory: ``method.compute("Kerguelen.shp", out_dir="outputs")``.

Example notebook
----------------

``examples/kerguelen_mass_balance.ipynb`` walks through the computation of
the mass balance of the Kerguelen archipelago from the published GRACE/-FO
M-SSA solution (https://doi.org/10.18715/IPGP.2023.lgquie56), which it
downloads from the IPGP data repository and converts with
``examples/download_ipgp_mssa.py``.
