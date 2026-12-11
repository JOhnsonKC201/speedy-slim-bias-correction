"""Monthly-mean ERA5 reference fields for the AIMIP-style diagnostics.

Reads the WeatherBench2 ERA5 store (6-hourly, 64x32 equiangular, conservative
regrid, anonymous GCS access) one calendar year at a time and reduces each year
to twelve monthly means. Every year is written to its own file under OUT_DIR,
so an interrupted run resumes where it stopped, and a final step concatenates
the years into one file.

Fields (names follow the AIMIP/CMOR short names the diagnostics use):

  tas    2 m temperature, K
  pr     precipitation rate, kg m-2 s-1 (from the 6-hourly accumulation)
  ta850  temperature at 850 hPa, K
  ta500  temperature at 500 hPa, K
  hus700 specific humidity at 700 hPa, g/kg

The store ends on 10 January 2023, so 2022 is the last full year.

Usage (any cwd):

    python tools/era5_monthly_reference.py --years 1979-2022 \\
        --out-dir /root/jcm/era5_monthly
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import xarray as xr

STORE = ("gs://weatherbench2/datasets/era5/"
         "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr")
SECONDS_PER_6H = 6 * 3600.0
WATER_DENSITY = 1000.0      # m of water to kg m-2


def parse_years(spec: str) -> list[int]:
    """``'1979-2022'`` or ``'1979,1980'`` to a sorted list of years."""
    if "-" in spec:
        first, last = (int(x) for x in spec.split("-"))
        return list(range(first, last + 1))
    return sorted(int(x) for x in spec.split(","))


def monthly_fields(ds: xr.Dataset, year: int) -> xr.Dataset:
    """Reduce one year of the 6-hourly store to monthly means."""
    sl = ds.sel(time=slice(f"{year}-01-01", f"{year}-12-31T18"))
    out = xr.Dataset({
        "tas": sl["2m_temperature"],
        "pr": sl["total_precipitation_6hr"] * WATER_DENSITY / SECONDS_PER_6H,
        "ta850": sl["temperature"].sel(level=850, drop=True),
        "ta500": sl["temperature"].sel(level=500, drop=True),
        "hus700": sl["specific_humidity"].sel(level=700, drop=True) * 1000.0,
    })
    out = out.resample(time="1MS").mean().load()
    if out.sizes["time"] != 12:
        raise ValueError(f"{year}: {out.sizes['time']} months, expected 12")
    out["tas"].attrs["units"] = "K"
    out["pr"].attrs["units"] = "kg m-2 s-1"
    out["ta850"].attrs["units"] = "K"
    out["ta500"].attrs["units"] = "K"
    out["hus700"].attrs["units"] = "g/kg"
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--years", default="1979-2022")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    years = parse_years(a.years)
    ds = xr.open_zarr(STORE, storage_options={"token": "anon"})
    t0 = time.time()
    for year in years:
        path = os.path.join(a.out_dir, f"era5_monthly_64x32_{year}.nc")
        if os.path.exists(path):
            continue
        monthly_fields(ds, year).to_netcdf(path + ".tmp")
        os.replace(path + ".tmp", path)
        print(f"{year} done (+{time.time() - t0:.0f}s)", flush=True)
    parts = [os.path.join(a.out_dir, f"era5_monthly_64x32_{y}.nc") for y in years]
    merged = xr.open_mfdataset(parts, combine="by_coords").load()
    final = os.path.join(a.out_dir, f"era5_monthly_64x32_{years[0]}-{years[-1]}.nc")
    merged.to_netcdf(final)
    print("wrote", final, flush=True)


if __name__ == "__main__":
    main()
