"""AIMIP-protocol free run of SPEEDY T31, plain or with a bias-correction term.

Integrates from 00 UTC 1 October 1978 to 00 UTC 1 January 2025 (AIMIP Phase 1:
three months of spin-up, then 1979-2024) under a forcing file built by
``tooling/aimip-forcing/prepare_forcing.py``: observed monthly SST and sea-ice
fraction with month-start anchors, interpolated linearly in time, and the
packaged SPEEDY land climatology. CO2 stays at the model default, as AIMIP
asks.

The model saves daily MEANS (``Model.run(output_averages=True)``) and each
segment is folded into calendar-month means before the next one runs, so the
monthly fields are exact means over every step of the month rather than means
of a few snapshots. Pressure-level fields are interpolated from those daily
means (log-p, ``bias_correction.pressure_levels``), which differs from
interpolating every step by the covariance of surface pressure and the field
within a day; that is small at T31 and is noted in the file metadata.

Output, one netCDF per run, monthly means on the T31 Gaussian grid:

  tas    near-surface air temperature (SPEEDY ``t0``), K
  ts     surface temperature (``tsfc``: SST over sea, slab or prescribed land), K
  stl_anom  slab-land temperature anomaly from the stl_am climatology, K
         (jax-gcm 3.1+; zero under --land-model prescribed)
  pr     precipitation, kg m-2 s-1
  evspsbl  surface evaporation, kg m-2 s-1 (with pr, closes the water budget:
         a term that removes humidity directly shows up as pr < evspsbl)
  ps     surface pressure, Pa
  term_water_flux  the term's UNconstrained column water source, kg m-2 s-1
         (negative = removes water; present only with --term)
  term_rain  rain the term itself makes, kg m-2 s-1 (water_constraint rain
         only; NOT in pr, add it for total precipitation)
  cap_water_flux   water jax-gcm's positivity cap adds back, kg m-2 s-1 (a
         constrained term must keep this small for the budget to close)
  mrsob snw mrro evspsbl_land tsl1  under --land-model slim only: SLIM's
         soil-water bucket and snow (kg m-2), runoff and land-tile evaporation
         (kg m-2 s-1) and top soil temperature (K), all per land-tile area
  ta850 ta500 ta250, hus850 hus700 hus500 (g/kg), ua850 ua250, va850, zg500 (m)
  n_frames, complete: days that went into each month, and whether it is whole

Usage (WSL, CPU):

    JAX_PLATFORMS=cpu python tools/run_aimip.py --land-model slab \\
        --forcing /root/jcm/data/forcing_aimip_t31_7810_2501.nc \\
        --out /root/jcm/aimip_out/aimip_plain_r1.nc

Add ``--term terms/<file>.npz`` to run with a bias-correction term, and
``--water-constraint column_zero`` to apply the hard water constraint to a term
saved without it (a test-time check; the default keeps the term's own setting).
``--land-model`` needs jax-gcm 3.1 or later (``speedy_physics(land_model=)``);
the November 2026 runs used the older jax-gcm, whose land was prescribed.
``--land-model slim`` needs the jax-gcm branch speedy-slim and ``--slim-file``,
SLIM's surface properties on the T31 grid (``jcm.data.mirror.make_slim_gaussian``).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import xarray as xr
from importlib import resources

import jcm
from jcm.forcing import ForcingData
from jcm.model import Model
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics
from jcm.terrain import TerrainData

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bias_correction import load_bias_correction  # noqa: E402
from bias_correction.era5_cache import (  # noqa: E402
    add_land_args, attach_slim, check_land_args)
from bias_correction.eval_protocol import chunk_spans  # noqa: E402
from bias_correction.monthly_means import MonthlyMeans  # noqa: E402
from bias_correction.nn_bias_correction import WATER_CONSTRAINTS  # noqa: E402
from bias_correction.pressure_levels import METHOD, sigma_to_pressure  # noqa: E402

START = "1978-10-01"
END = "2025-01-01"
SAVE_DAYS = 1.0
GRAVITY = 9.80665
PLEV = {"temperature": ("ta", (850.0, 500.0, 250.0)),
        "specific_humidity": ("hus", (850.0, 700.0, 500.0)),
        "u_wind": ("ua", (850.0, 250.0)),
        "v_wind": ("va", (850.0,)),
        "geopotential": ("zg", (500.0,))}


def aimip_fields(ds: xr.Dataset) -> xr.Dataset:
    """The fields this run keeps, from one segment of daily-mean frames."""
    levels = sorted({lev for _, levs in PLEV.values() for lev in levs})
    plev = sigma_to_pressure(ds, levels, variables=tuple(PLEV))
    out = {
        "tas": ds["surface_flux.t0"],
        "ts": ds["surface_flux.tsfc"],
        "pr": ds["surface_exchange.precipitation"],
        "evspsbl": ds["surface_exchange.evaporation"],
        "ps": ds["normalized_surface_pressure"] * 1.0e5,
    }
    # jax-gcm 3.1+ publishes the slab land's temperature anomaly from the
    # stl_am climatology (zero everywhere under land_model="prescribed").
    if "land_model.stl_anom" in ds:
        out["stl_anom"] = ds["land_model.stl_anom"]
    # SLIM's land water and top soil layer (land_model="slim" only).
    for short, name in (("mrsob", "slim_land.water"), ("snw", "slim_land.snow"),
                        ("mrro", "slim_land.runoff"),
                        ("evspsbl_land", "slim_land.evaporation")):
        if name in ds:
            out[short] = ds[name]
    if "slim_land.soil_temperature" in ds:
        soil = ds["slim_land.soil_temperature"]
        layer_dim = next(d for d in soil.dims if d not in ("time", "lon", "lat"))
        out["tsl1"] = soil.isel({layer_dim: 0}, drop=True)
    for short, name in (("term_water_flux", "bias_term_water_flux"),
                        ("term_rain", "bias_term_rain"),
                        ("cap_water_flux",
                         "water_positivity_correction.column_water_source")):
        if name in ds:
            out[short] = ds[name]
    for var, (short, levs) in PLEV.items():
        for lev in levs:
            field = plev[var].sel(level=lev, drop=True)
            # The arithmetic keeps the source units attribute, so relabel.
            if var == "specific_humidity":
                field = (field * 1000.0).assign_attrs(units="g/kg")
            elif var == "geopotential":
                field = (field / GRAVITY).assign_attrs(units="m")
            out[f"{short}{int(lev)}"] = field
    keep = xr.Dataset(out)
    keep["time_bounds"] = ds["time_bounds"]
    return keep.drop_vars([c for c in keep.coords
                           if c not in ("time", "lon", "lat")])


def build_physics(term_path: str | None, land_model: str,
                  water_constraint: str | None = None,
                  evap_res_scale: float | None = None):
    """SPEEDY (with the given land) plus an optional bias-correction term.

    ``land_model`` is ``"slab"`` (SPEEDY's prognostic slab land, jax-gcm
    3.1+), ``"prescribed"`` (land temperature held at the climatology) or
    ``"slim"`` (SLIM's buckets and soil column, jax-gcm branch speedy-slim).
    It is always passed explicitly so the output file can record it.
    ``water_constraint`` overrides the term's saved setting (``None`` keeps it).
    ``evap_res_scale`` multiplies SLIM's evaporative resistance map (SLIM only;
    ``None`` keeps SLIM's maps as they are).
    """
    slim_params = None
    if evap_res_scale is not None:
        if land_model != "slim":
            raise SystemExit("--evap-res-scale applies to --land-model slim only")
        from jcm.physics.surface.slim.slim_land import SlimParameters
        slim_params = SlimParameters(evap_res_scale=float(evap_res_scale))
    physics = speedy_physics(land_model=land_model, slim_params=slim_params)
    if term_path:
        term = load_bias_correction(term_path)
        if water_constraint is not None:
            term = term.rebuild(term.weights.get_value(),
                                water_constraint=water_constraint)
        physics = physics + term
    return physics


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--forcing", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--term", default=None)
    p.add_argument("--water-constraint", default=None,
                   choices=WATER_CONSTRAINTS,
                   help="override the term's saved water constraint (default: "
                        "keep it)")
    p.add_argument("--start", default=START)
    p.add_argument("--end", default=END)
    p.add_argument("--chunk-days", type=float, default=73.0)
    p.add_argument("--align", default="by_date_interp",
                   help="forcing.align; wrap_year only for smoke tests on the "
                        "packaged climatology")
    p.add_argument("--evap-res-scale", type=float, default=None,
                   help="SLIM calibration lever: multiply the evaporative "
                        "resistance map (default: SLIM's maps unchanged)")
    add_land_args(p)
    a = p.parse_args()
    if "--land-model" not in " ".join(sys.argv):
        raise SystemExit("--land-model is required, so every run states it")
    check_land_args(a)

    total_days = float((np.datetime64(a.end) - np.datetime64(a.start))
                       / np.timedelta64(1, "D"))
    coords = get_speedy_coords(layers=8, spectral_truncation=31)
    bc = resources.files("jcm.data.bc.t30.clim")
    terrain = TerrainData.from_file(bc / "terrain.nc", coords=coords)
    # AIMIP values sit on the first of each month and are interpolated
    # linearly between them: month-start anchors, by_date_interp.
    forcing = ForcingData.from_file(a.forcing, coords=coords,
                                    align_mode=a.align,
                                    monthly_anchors="month_start")
    forcing = attach_slim(forcing, coords, a.slim_file)
    model = Model(coords=coords, terrain=terrain,
                  physics=build_physics(a.term, a.land_model,
                                        a.water_constraint, a.evap_res_scale),
                  start_time=a.start, time_step=30.0)

    spans = chunk_spans(total_days, a.chunk_days, SAVE_DAYS)
    print(f"{a.start} to {a.end}: {total_days:.0f} days in {len(spans)} "
          f"segments, term={a.term or 'none'}", flush=True)
    acc = MonthlyMeans()
    t0 = time.time()
    for i, span in enumerate(spans):
        kw = dict(forcing=forcing, save_interval=SAVE_DAYS, total_time=span,
                  output_averages=True)
        preds = model.run(**kw) if i == 0 else model.resume(**kw)
        ds = preds.to_xarray()
        ds = ds.assign_coords({c: np.asarray(ds[c].values) for c in ds.coords})
        if not bool(np.isfinite(ds["temperature"].values).all()):
            raise SystemExit(f"segment {i + 1} went non-finite "
                             f"near {str(ds.time.values[-1])[:10]}")
        acc.add(aimip_fields(ds))
        if (i + 1) % 5 == 0 or i + 1 == len(spans):
            done = sum(spans[:i + 1])
            rate = (time.time() - t0) / done * 365.0 / 60.0
            print(f"  {i + 1}/{len(spans)} through {str(ds.time.values[-1])[:10]}"
                  f"  {rate:.2f} min per simulated year", flush=True)

    out = acc.result()
    out.attrs = {
        "title": "SPEEDY T31 under AIMIP Phase 1 boundary conditions",
        "forcing_file": os.path.abspath(a.forcing),
        "term": os.path.abspath(a.term) if a.term else "none (plain SPEEDY)",
        "land_model": a.land_model,
        "slim_file": os.path.abspath(a.slim_file) if a.slim_file else "n/a",
        "evap_res_scale": (a.evap_res_scale if a.evap_res_scale is not None
                           else (1.0 if a.land_model == "slim" else "n/a")),
        "water_constraint": (a.water_constraint or "as saved in the term")
                            if a.term else "n/a",
        "jcm_version": getattr(jcm, "__version__", "unknown"),
        "start": a.start, "end": a.end,
        "averaging": "monthly means of daily-mean frames (output_averages)",
        "pressure_levels": METHOD + "; interpolated from daily means",
        "tas": "SPEEDY t0, the near-surface air temperature diagnostic",
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_netcdf(a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
