"""Download the published GRACE/-FO M-SSA solution and convert it for gracemb.

The GRACE/-FO M-SSA Level-3 solution of Gauer et al. (2023), January 2003 to
September 2022, is distributed by the IPGP data repository
(https://doi.org/10.18715/IPGP.2023.lgquie56, Licence Ouverte / Open Licence
2.0) as one ``GRACE_MSSA_<year>_<month>.xyz`` file per month: a commented
header followed by ``lon;lat;EWH`` rows on a global 1° grid (nodes at
integer degrees, longitudes 0 to 360), EWH in cm.

This script downloads the monthly files through the Dataverse API (already
downloaded files are skipped, so an interrupted run can be resumed) and
gathers them into a :class:`gracetbox.GRACECollectionGrid` saved as a pickle
readable by :meth:`gracetbox.GRACECollectionGrid.read_pickle`.

The published files hold no uncertainty: ``sigma_ewh`` is set to zero, so
MILLS regressions are not weighted and uncertainties are not meaningful.

Usage, from the ``examples`` directory::

    python download_ipgp_mssa.py

The pickle is written to
``data/GRACEs_solutions/GRACE(-FO)_MSSA_v2023_IPGP.pkl``.
"""

import argparse
import datetime
import json
import os
import re
import time
import urllib.request

import pandas as pd
import xarray as xr
from gracetbox import GRACECollectionGrid
from gracetbox.grid.format import grid360to180

DOI = "doi:10.18715/IPGP.2023.lgquie56"
API_URL = "https://dataverse.ipgp.fr/api"
FILE_PATTERN = re.compile(r"GRACE_MSSA_(\d{4})_(\d{2})\.xyz$")

HERE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RAW_DIR = os.path.join(HERE_DIR, "data", "GRACEs_solutions", "IPGP_MSSA_v2023")
DEFAULT_OUT_FILE = os.path.join(HERE_DIR, "data", "GRACEs_solutions", "GRACE(-FO)_MSSA_v2023_IPGP.pkl")


def _get(url: str, timeout: float = 120.0, retries: int = 5, wait: float = 10.0) -> bytes:
    """Return the body of ``url``, retrying on errors.

    The IPGP server occasionally answers with transient errors (502) or
    timeouts: each request is attempted up to ``retries`` times, ``wait``
    seconds apart.
    """
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except OSError as error:
            if attempt == retries:
                raise
            print(f"{url}: attempt {attempt} failed ({error}), retrying")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def list_files() -> list[dict]:
    """List the monthly files of the dataset.

    Returns
    -------
    list of dict
        One ``{"id", "filename", "filesize"}`` entry per monthly file, sorted
        by file name.
    """
    url = f"{API_URL}/datasets/:persistentId/?persistentId={DOI}"
    metadata = json.loads(_get(url))
    files = [
        {
            "id": f["dataFile"]["id"],
            "filename": f["dataFile"]["filename"],
            "filesize": f["dataFile"]["filesize"],
        }
        for f in metadata["data"]["latestVersion"]["files"]
        if FILE_PATTERN.search(f["dataFile"]["filename"])
    ]
    return sorted(files, key=lambda f: f["filename"])


def download_files(raw_dir: str, retries: int = 3, wait: float = 10.0) -> list[str]:
    """Download the monthly files that are missing from ``raw_dir``.

    Parameters
    ----------
    raw_dir : str
        Directory receiving the ``.xyz`` files.
    retries : int, default 3
        Number of attempts per file when the download is incomplete, on top
        of the retries of each request.
    wait : float, default 10.0
        Seconds to wait between two attempts.

    Returns
    -------
    list of str
        Paths of all the monthly files.
    """
    os.makedirs(raw_dir, exist_ok=True)
    files = list_files()
    paths = []
    for i, f in enumerate(files, start=1):
        path = os.path.join(raw_dir, f["filename"])
        paths.append(path)
        if os.path.exists(path) and os.path.getsize(path) == f["filesize"]:
            continue
        for attempt in range(1, retries + 1):
            try:
                content = _get(f"{API_URL}/access/datafile/{f['id']}")
                if len(content) != f["filesize"]:
                    raise OSError(f"incomplete download ({len(content)} of {f['filesize']} bytes)")
                with open(path + ".part", "wb") as out:
                    out.write(content)
                os.replace(path + ".part", path)
                print(f"[{i}/{len(files)}] {f['filename']}")
                break
            except OSError as error:
                print(f"[{i}/{len(files)}] {f['filename']}: attempt {attempt} failed ({error})")
                if attempt == retries:
                    raise
                time.sleep(wait)
    return paths


def read_month(path: str) -> xr.DataArray:
    """Read one monthly file as an EWH grid (cm) on ``lat`` / ``lon``."""
    year, month = map(int, FILE_PATTERN.search(os.path.basename(path)).groups())
    table = pd.read_csv(path, sep=";", comment="#")
    table = table[table["lon"] < 360]  # 360° duplicates 0°
    grid = table.set_index(["lat", "lon"])["EWH"].to_xarray().sortby("lat", ascending=False)
    return grid.expand_dims(date=[datetime.date(year, month, 15)])


def convert(paths: list[str], out_file: str) -> GRACECollectionGrid:
    """Gather the monthly files into a collection and save it as a pickle.

    Parameters
    ----------
    paths : list of str
        Monthly ``.xyz`` files.
    out_file : str
        Path of the output pickle.

    Returns
    -------
    gracetbox.GRACECollectionGrid
        The collection: ``ewh`` in cm, ``sigma_ewh`` set to zero, longitudes
        in [-180, 180).
    """
    ewh = xr.concat([read_month(p) for p in sorted(paths)], dim="date")

    grace = GRACECollectionGrid().from_xarray(ewh)
    grace.data = grid360to180(grace.data)
    grace.name = "GRACE(-FO) MSSA v2023 (IPGP)"
    grace.missions = ["GRACE", "GRACE-FO"]
    grace.type = "GSM"
    grace.centers = ["CSR", "GFZ", "ITSG", "JPL"]
    grace.unit = "Equivalent Water Height [cm]"
    # Processing of the published solution (Gauer et al., 2023). The filter
    # steps are written as gracetbox records them, so that gracemb can infer
    # the filters to apply to the unity synthetic signal.
    grace.processing = [
        "C1,0, C1,1, S1,1 replaced with TN-13",
        "C2,0, C3,0 replaced with TN-14",
        "DDK7 filtered",
        "LE (DDK7) filtered",
        "Converted to EWH",
        "Converted to Grid",
        "Interpolated using M-SSA (M=None NComp=8)",
        "MSSA Filter (M=13 NComp=8)",
        "Read from the IPGP data repository (doi:10.18715/IPGP.2023.lgquie56)",
    ]
    grace.update()
    grace.to_pickle(out_file)
    return grace


def main() -> None:
    """Download the published solution and write the gracemb-ready pickle."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR, help="directory of the downloaded .xyz files")
    parser.add_argument("--out", default=DEFAULT_OUT_FILE, help="output pickle")
    parser.add_argument("--skip-download", action="store_true", help="only convert the files already in --raw-dir")
    args = parser.parse_args()

    if args.skip_download:
        paths = [os.path.join(args.raw_dir, f) for f in os.listdir(args.raw_dir) if FILE_PATTERN.search(f)]
    else:
        paths = download_files(args.raw_dir)
    grace = convert(paths, args.out)
    print(grace)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
