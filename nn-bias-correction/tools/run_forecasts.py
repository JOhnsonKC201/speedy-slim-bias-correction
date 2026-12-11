"""Ten-day forecasts from ERA5, for the WeatherBench 2 comparison.

Runs plain SPEEDY, or SPEEDY plus a trained term, from ERA5 at every 00 and
12 UTC initialisation of one year, saves 6-hourly output to ten days, puts it
on pressure levels and onto WB2's 64x32 grid, and writes the headline fields
in the layout tools/score_forecasts.py reads.

    python tools/run_forecasts.py
    WB_TERM=terms/online_term_t31_big_insol_vt.npz WB_TAG=big_insol_vt \
        python tools/run_forecasts.py

Environment:
  WB_YEAR     initialisation year (default 2020, WB2's evaluation year)
  WB_TERM     .npz term added to the physics (default none: plain SPEEDY)
  WB_TAG      output name (default "plain")
  WB_EVERY    use every Nth initialisation (default 1, all 732 in 2020)
  WB_OUT_DIR  output directory (default <project>/wb2_out)

Initial conditions are ERA5 from the WB2 64x32 store, regridded to T31 by
jcm.data.era5. For a T31 model jcm would open the 1.5-degree store, about
11 GB for a year of these fields; the 64x32 store is under 1 GB and close to
T31 in resolution. That is a pilot choice and goes into the write-up with the
scores. Boundary conditions are the SST climatology the free-run evaluation
uses; ten days is too short for SST anomalies to matter much.

Output ``wb2_forecasts_<tag>_<year>.nc``: float32 on
(time, prediction_timedelta, longitude, latitude), ``time`` the
initialisation and ``prediction_timedelta`` the lead in hours (6 to 240), in
WB2 units (m2/s2, K, kg/kg, m/s). It is rewritten every CHECKPOINT
initialisations, and a rerun resumes after the last one written, but only if
the file has the same tag, term and pressure-level method; anything else is
refused rather than continued.
"""
import os
import sys
import time

import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from importlib import resources

import jcm.data.era5 as era5
from dinosaur import spherical_harmonic
from dinosaur.horizontal_interpolation import ConservativeRegridder
from jcm.constants import p0 as P0_PA
from jcm.date import to_datetime
from jcm.forcing import ForcingData
from jcm.model import Model
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics
from jcm.physics_interface import PhysicsState
from jcm.terrain import TerrainData
# tools/ sits one level under the project root; see _paths.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _paths import PROJECT_ROOT  # noqa: E402

from bias_correction import load_bias_correction  # noqa: E402
from bias_correction.pressure_levels import METHOD, sigma_to_pressure  # noqa: E402

YEAR = int(os.environ.get("WB_YEAR", "2020"))
TERM = os.environ.get("WB_TERM", "")
TAG = os.environ.get("WB_TAG", "plain")
EVERY = int(os.environ.get("WB_EVERY", "1"))
OUT_DIR = os.environ.get("WB_OUT_DIR") or os.path.join(PROJECT_ROOT, "wb2_out")
LEAD_DAYS = 10.0
SAVE_DAYS = 0.25
CHECKPOINT = 50
# A file is resumed only if these attributes match the run being started.
IDENTITY = ("tag", "term", "pressure_levels")
REPLACE_TRIES, REPLACE_WAIT_S = 60, 10
# WB2 name -> (model variable, pressure level in hPa).
HEADLINE = {
    "geopotential_500": ("geopotential", 500.0),
    "temperature_850": ("temperature", 850.0),
    "specific_humidity_700": ("specific_humidity", 700.0),
    "u_component_of_wind_850": ("u_wind", 850.0),
    "v_component_of_wind_850": ("v_wind", 850.0),
}
LEVELS = sorted({lev for _, lev in HEADLINE.values()})
MODEL_VARS = sorted({var for var, _ in HEADLINE.values()})


def wb2_grid():
    """WB2's 64x32 equiangular grid: no pole rows, centres at +-87.1875."""
    return spherical_harmonic.Grid(longitude_nodes=64, latitude_nodes=32,
                                   latitude_spacing="equiangular")


def initial_state(at: xr.Dataset) -> PhysicsState:
    """The PhysicsState jcm.data.era5.initial_state builds, from one sample."""
    def grab(name):
        return jnp.asarray(at[name].values)
    return PhysicsState(
        u_wind=grab("u"), v_wind=grab("v"), temperature=grab("T"),
        specific_humidity=grab("q"), geopotential=grab("z"),
        normalized_surface_pressure=jnp.asarray(at["sp"].values) / P0_PA)


def empty_output(inits, leads_h, grid):
    lon = np.rad2deg(np.asarray(grid.longitudes))
    lat = np.rad2deg(np.asarray(grid.latitudes))
    shape = (len(inits), len(leads_h), lon.size, lat.size)
    dims = ("time", "prediction_timedelta", "longitude", "latitude")
    return xr.Dataset(
        {name: (dims, np.full(shape, np.nan, dtype=np.float32))
         for name in HEADLINE},
        coords={"time": inits.values, "prediction_timedelta": leads_h,
                "longitude": lon, "latitude": lat},
        attrs={"done": 0, "tag": TAG, "term": TERM or "none",
               "pressure_levels": METHOD,
               "initial_conditions": "ERA5 WB2 64x32 store, regridded to T31",
               "boundary_conditions": "jcm t30 SST climatology"})


def resumable(path, out):
    """The finished part of an earlier run of this same forecast set, or None.

    Refuses a file made by a different run (another term under the same tag,
    or an older interpolation) instead of continuing it.
    """
    if not os.path.exists(path):
        return None
    prev = xr.load_dataset(path)
    differs = [k for k in IDENTITY if prev.attrs.get(k) != out.attrs[k]]
    if differs or not np.array_equal(prev.time.values, out.time.values):
        raise SystemExit(
            f"{path} is from a different run (mismatch: "
            f"{', '.join(differs) or 'initialisations'}); move it away or choose "
            "another WB_TAG")
    return prev


def checkpoint(out, path):
    """Write `out` to `path` through a .tmp file; False if the replace failed.

    Windows refuses to replace a file another process has open (for example
    score_forecasts.py reading it), so a failed replace waits for the next
    checkpoint, and the last one retries for up to ten minutes.
    """
    out.to_netcdf(path + ".tmp")
    try:
        os.replace(path + ".tmp", path)
        return True
    except PermissionError:
        return False


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"wb2_forecasts_{TAG}_{YEAR}.nc")
    inits = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31 12:00",
                          freq="12h")[::EVERY]
    leads_h = np.arange(1, int(LEAD_DAYS / SAVE_DAYS) + 1) * int(SAVE_DAYS * 24)

    coords = get_speedy_coords(layers=8, spectral_truncation=31)
    bc = resources.files("jcm.data.bc.t30.clim")
    terrain = TerrainData.from_file(bc / "terrain.nc", coords=coords)
    forcing = ForcingData.from_file(bc / "forcing.nc", coords=coords)
    physics = speedy_physics()
    if TERM:
        physics = physics + load_bias_correction(TERM)
    model = Model(coords=coords, terrain=terrain, physics=physics,
                  start_time=str(inits[0]), time_step=30.0)
    grid = wb2_grid()
    regrid = ConservativeRegridder(coords.horizontal, grid)

    out = empty_output(inits, leads_h, grid)
    prev = resumable(path, out)
    if prev is not None:
        out = prev
        print(f"resuming after {int(out.attrs['done'])} of {len(inits)}", flush=True)

    # See the module docstring for why the 64x32 store.
    era5.select_store = lambda nlon: era5.WB2_ERA5_STORES[0][1]
    ics = era5.dataset_on_model_grid(
        coords, f"{YEAR}-01-01", f"{YEAR}-12-31", freq="12h",
        variables=("u", "v", "T", "q", "z")).sel(time=inits.values)

    t0, first = time.time(), int(out.attrs["done"])
    for i in range(first, len(inits)):
        # One compiled model for every start: only the clock moves.
        model.start_time = to_datetime(str(inits[i]), name="start_time")
        ds = model.run(initial_state=initial_state(ics.isel(time=i)),
                       forcing=forcing, save_interval=SAVE_DAYS,
                       total_time=LEAD_DAYS).to_xarray()
        lead = (ds.time.values - inits[i].to_datetime64()) / np.timedelta64(1, "h")
        if not np.array_equal(lead, leads_h):
            raise RuntimeError(f"init {inits[i]}: leads {lead[:3]}... != {leads_h[:3]}...")
        plev = sigma_to_pressure(ds, LEVELS, variables=MODEL_VARS)
        for name, (var, lev) in HEADLINE.items():
            field = jnp.asarray(plev[var].sel(level=lev).values)  # (lead, lon, lat)
            out[name][i] = np.asarray(regrid(field), dtype=np.float32)
        out.attrs["done"] = i + 1
        if (i + 1) % CHECKPOINT == 0 and i + 1 < len(inits):
            rate = (time.time() - t0) / (i + 1 - first)
            saved = checkpoint(out, path)
            print(f"{i + 1}/{len(inits)} {'written' if saved else 'NOT written (file in use)'},"
                  f" {rate:.1f}s per forecast", flush=True)

    for _ in range(REPLACE_TRIES):
        if checkpoint(out, path):
            print(f"{int(out.attrs['done'])}/{len(inits)} written to {path}", flush=True)
            return
        time.sleep(REPLACE_WAIT_S)
    raise SystemExit(f"could not replace {path}, which is open elsewhere; "
                     f"the finished forecasts are in {path}.tmp")


if __name__ == "__main__":
    main()
