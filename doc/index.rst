gracemb
=======

**gracemb** estimates the mass balance of a source of interest (lake,
reservoir, glacier, ice cap, ...) from GRACE and GRACE-FO gridded solutions.
It implements **MILLS** (MItigating Leakage through Least-Squares), which
corrects both the outward and inward leakage caused by filtering using only
the geometry of the source and the filter applied to the solution, together
with direct integration and scaling-factor methods for comparison.

gracemb relies on `gracetbox <https://github.com/LMGauer/gracetbox>`_ to
read, filter and convert the GRACE / GRACE-FO solutions.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   installation
   quickstart
   methods

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
