# gracemb

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25217160.svg)](https://doi.org/10.5281/zenodo.25217160)

**gracemb** estimates the mass balance of a source of interest (lake,
reservoir, glacier, ice cap, ...) from GRACE and GRACE-FO gridded solutions.
It implements **MILLS** (MItigating Leakage through Least-Squares), which
corrects both the outward and inward leakage caused by filtering using only
the geometry of the source and the filter applied to the solution, together
with direct integration and scaling-factor methods for comparison.

gracemb relies on [gracetbox](https://github.com/LMGauer/gracetbox) to read,
filter and convert the GRACE / GRACE-FO solutions.

## Installation

gracemb is installed in a [conda](https://conda-forge.org/download/)
environment:

```bash
git clone https://github.com/LMGauer/gracemb.git
cd gracemb
conda env create -f environment.yml
conda activate gracemb
python -m pip install --no-deps .
```

`environment.yml` installs the dependencies from conda-forge and gracetbox
from its GitHub repository. Check the installation:

```bash
python -c "import gracemb; print(gracemb.__version__)"
```

## Quick start

gracemb works on a `gracetbox.GRACECollectionGrid`: a time series of
equivalent water height (EWH) grids (`ewh`, cm) with their 1σ uncertainties
(`sigma_ewh`). The source of interest is given by a shapefile.

```python
from gracetbox import GRACECollectionGrid
from gracemb import MILLSMethod

grace = GRACECollectionGrid().read_pickle("GRACE(-FO)_MSSA.pkl")

method = MILLSMethod(grace_collection_grid=grace, buffer=300)
mass_balance = method.compute("examples/data/shapefiles/kerguelen/Kerguelen.shp")

mass_balance.to_csv("kerguelen_mass_balance.csv")
```

`compute` returns a `pandas.DataFrame` indexed by date with the columns
`volume` (km³), `height` (cm), `surface` (km²), `sigma_volume` (km³) and
`sigma_height` (cm).

The filters applied to the GRACE / GRACE-FO solution (DDK, Lobe-Edge,
Gaussian) are inferred from its processing history, or can be given explicitly:
`MILLSMethod(grace, ddk_filter_level=7, le_ddk_filter_level=7)`.

| Method | Class | Principle |
|---|---|---|
| MILLS | `MILLSMethod` | Monthly least-squares fit `G_obs = a F(H_1) + b` of the filtered unity synthetic signal of the source to the GRACE / GRACE-FO data; corrects outward (slope `a`) and inward (offset `b`) leakage |
| Direct integration | `IntegrationMethod` | Sums the EWH over the source; no leakage correction |
| Scaling factor | `ScalingFactorMethod` | Direct integration rescaled by a time-independent factor, integral ratio (IR) or least-squares (LS); corrects outward leakage only |

Here `H_1` is the unity synthetic signal of the source (fraction of each grid
cell covered by the source) and `F(H_1)` its version filtered like the GRACE /
GRACE-FO solution. The mass balance is obtained by integrating `(a + b) H_1`
over the source. See the [methods page](https://lmgauer.github.io/gracemb/methods.html)
of the documentation for details.

> **Note.** Uncertainty estimation is under active development: treat
> `sigma_volume` and `sigma_height` as provisional.

## Example notebook

[`examples/kerguelen_mass_balance.ipynb`](examples/kerguelen_mass_balance.ipynb)
computes the mass balance of the Kerguelen archipelago step by step: reading
GRACE / GRACE-FO grids, MILLS computation, trend and seasonal amplitude, and
CSV export.
Besides gracemb, it needs `jupyterlab` and `cartopy` (maps).

The Kerguelen shapefile is included. The notebook uses the published
GRACE/-FO M-SSA Level-3 solution (Gauer et al., 2023; 2003-01 to 2022-09,
<https://doi.org/10.18715/IPGP.2023.lgquie56>, Licence Ouverte 2.0). On
first run, it is downloaded from the IPGP data repository (about 400 MB) and
converted by [`examples/download_ipgp_mssa.py`](examples/download_ipgp_mssa.py),
which can also be run on its own:

```bash
python examples/download_ipgp_mssa.py
```

## Documentation

```bash
conda install -c conda-forge sphinx sphinx_rtd_theme
sphinx-build -b html doc doc/_build/html
```

The documentation is published at <https://lmgauer.github.io/gracemb/>. It
describes the installation, the methods and the API.

## Development

```bash
conda install -c conda-forge pytest ruff=0.16.6
python -m pip install --no-deps -e .
pytest tests/
ruff check gracemb
```

## Citation

If you use gracemb, please cite:

> Gauer, L.-M., Chanard, K., & Fleitout, L. (2026). gracemb (Version 1.0.0)
> [Software]. Zenodo. <https://doi.org/10.5281/zenodo.25217161>

This DOI identifies version 1.0.0; the DOI
[10.5281/zenodo.25217160](https://doi.org/10.5281/zenodo.25217160) always
resolves to the latest version.

The MILLS method is described in a manuscript in preparation (Gauer, L.-M.,
Chanard, K., Fleitout, L., Crétaux, J.-F., & Grandin, R.); this section will be
updated once it is published.

## License

gracemb is distributed under the
[GNU General Public License v3.0 or later](LICENSE).
