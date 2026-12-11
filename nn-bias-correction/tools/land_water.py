"""Land water of AIMIP runs: rain, evaporation, runoff and the SLIM buckets.

For each run and period, over land (land fraction above one half) and over
land without SLIM's glaciers, writes land_water.csv with the area-weighted
means of precipitation, evaporation (grid box, and SLIM's land tile alone),
runoff, the soil water and snow buckets (kg/m2) and their linear trends (kg/m2
per decade, from annual means). The land budget residual is
P - E_land - runoff - d(soil water + snow)/dt in mm/day; it uses SLIM's land
evaporation because the grid-box E of a coastal cell includes its sea part.
Runs without SLIM output (slab or prescribed land) get P and E only. Usage (any cwd):

    python tools/land_water.py --slim-file /root/jcm/data/slim_t31.nc \\
        --run plain_slab=/root/jcm/aimip_out/aimip_plain_slab_r1.nc \\
        --run plain_slim=/root/jcm/aimip_out/aimip_plain_slim_r1.nc \\
        --out /root/jcm/aimip_diag_slim/land_water.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aimip_diagnostics import land_masks, load_run, on_common_grid  # noqa: E402

SEC_PER_DAY = 86400.0
PERIODS = {"1979-2014 train": ("1979-01", "2014-12"),
           "2015-2024 test": ("2015-01", "2024-12")}
FLUXES = (("P", "pr"), ("E", "evspsbl"), ("E_land", "evspsbl_land"),
          ("runoff", "mrro"))
DAYS_PER_DECADE = 3652.5
STORES = (("soil_water", "mrsob"), ("snow", "snw"))


def area_mean(da: xr.DataArray, mask: xr.DataArray) -> xr.DataArray:
    w = np.cos(np.deg2rad(da.lat)) * mask
    return (da * w).sum(("lat", "lon")) / w.sum(("lat", "lon"))


def decade_trend(series: xr.DataArray) -> float:
    annual = series.groupby("time.year").mean()
    return float(np.polyfit(annual.year.values, annual.values, 1)[0] * 10.0)


def land_water(runs: dict, regions: dict) -> pd.DataFrame:
    rows = []
    for tag, ds in runs.items():
        for period, (start, end) in PERIODS.items():
            part = ds.sel(time=slice(start, end))
            if part.sizes["time"] == 0:
                continue
            for region, mask in regions.items():
                row = {"run": tag, "period": period, "region": region}
                for name, var in FLUXES:
                    if var in part:
                        row[name] = float(area_mean(part[var], mask).mean()) * SEC_PER_DAY
                for name, var in STORES:
                    if var in part:
                        series = area_mean(part[var], mask)
                        row[name] = float(series.mean())
                        row[f"{name}_trend_per_decade"] = decade_trend(series)
                if "runoff" in row:
                    storage = (row["soil_water_trend_per_decade"]
                               + row["snow_trend_per_decade"]) / DAYS_PER_DECADE
                    row["budget_residual"] = (row["P"] - row["E_land"]
                                              - row["runoff"] - storage)
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", action="append", required=True, help="TAG=PATH")
    p.add_argument("--slim-file", required=True, help="SLIM properties on the model grid")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    runs = on_common_grid({t: load_run(path) for t, path in
                           (item.split("=", 1) for item in a.run)})
    first = next(iter(runs.values()))
    land, _ = land_masks(first.lat, first.lon)
    glc = xr.open_dataset(a.slim_file)["glc_mask"].transpose("lat", "lon")
    if float(np.abs(glc.lat.values - first.lat.values).max()) > 1e-3:
        raise ValueError("SLIM file is not on the runs' grid")
    glacier = xr.DataArray(glc.values > 0.5, coords=land.coords, dims=land.dims)
    regions = {"land": land.astype(float),
               "land_no_glacier": (land & ~glacier).astype(float)}
    table = land_water(runs, regions)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    table.to_csv(a.out, index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
