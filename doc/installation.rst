Installation
============

gracemb is installed in a `conda <https://conda-forge.org/download/>`_
environment. Its dependency gracetbox relies on packages distributed through
conda-forge (``lenapy``, ``pyshtools``).

.. code-block:: bash

   git clone https://github.com/LMGauer/gracemb.git
   cd gracemb
   conda env create -f environment.yml
   conda activate gracemb
   python -m pip install --no-deps .

``environment.yml`` installs the dependencies from conda-forge and
`gracetbox <https://github.com/LMGauer/gracetbox>`_ from its GitHub
repository. Use ``python -m pip install --no-deps -e .`` for an editable
(development) install.

If gracetbox is already installed from a local clone, install gracemb in the
same environment with ``python -m pip install --no-deps .``.

Check the installation:

.. code-block:: bash

   python -c "import gracemb; print(gracemb.__version__)"

Optional dependencies
---------------------

- ``panel``: parameter forms of :mod:`gracemb.gui`;
- ``jupyterlab`` and ``matplotlib``: example notebook.

.. code-block:: bash

   conda install -c conda-forge panel jupyterlab

Development
-----------

.. code-block:: bash

   conda install -c conda-forge pytest ruff=0.16.6 sphinx sphinx_rtd_theme
   pytest tests/
   ruff check gracemb
   sphinx-build -b html doc doc/_build/html
