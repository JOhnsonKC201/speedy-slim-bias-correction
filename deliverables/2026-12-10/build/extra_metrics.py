"""Two CSVs the diagnostics tools do not write, from the run files in WSL.

headline.csv     the five headline scores of the falsifier (RMS of the
                 1979-2014 mean bias vs ERA5) for plain slab and plain SLIM.
sensitivity.csv  1979-1980, slab and SLIM with SLIM's evaporative resistance
                 scaled by 1, 0.5 and 0.25: land evaporation and 2 m T bias,
                 and the headline scores. The three SLIM runs are the laptop
                 gate runs (same machine, so only the scale differs); the
                 slab row is the server run.
Run in WSL with jcm-experiments' nn-bias-correction on sys.path:
    python extra_metrics.py OUT_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from bias_correction.falsifier import headline_metrics
from tools.aimip_diagnostics import era5_on_model_grid, land_masks, load_run, on_common_grid

ERA = "/root/jcm/era5_monthly/era5_monthly_64x32_1979-2022.nc"
OUT_RUNS = "/root/jcm/aimip_out"
GATE = "/root/jcm/slim_gate"
FULL = {"plain_slab": f"{OUT_RUNS}/aimip_plain_slab_r1.nc",
        "plain_slim": f"{OUT_RUNS}/aimip_plain_slim_r1.nc"}
SENS = {"plain_slab": (FULL["plain_slab"], None),
        "slim_x1": (f"{GATE}/aimip_plain_slim_gate.nc", 1.0),
        "slim_x0.5": (f"{GATE}/aimip_plain_slim_ers0p5.nc", 0.5),
        "slim_x0.25": (f"{GATE}/aimip_plain_slim_ers0p25.nc", 0.25)}
GATE_SPAN = ("1979-01", "1980-12")
SEC_PER_DAY = 86400.0


def land_mean(da: xr.DataArray, land: xr.DataArray) -> float:
    w = (xr.ones_like(da) * np.cos(np.deg2rad(da.lat))).where(land, 0.0)
    return float((da * w).sum() / w.sum())


def main(out: Path) -> None:
    runs = on_common_grid({t: load_run(p) for t, p in FULL.items()}
                          | {t: load_run(p) for t, (p, _) in SENS.items() if t != "plain_slab"})
    first = runs["plain_slab"]
    era = era5_on_model_grid(ERA, first.lat, first.lon)
    land, _ = land_masks(first.lat, first.lon)

    rows = [{"run": t, "metric": m, "value": v}
            for t in FULL for m, v in headline_metrics(runs[t], era).items()]
    pd.DataFrame(rows).to_csv(out / "headline.csv", index=False)

    rows = []
    for tag, (_, scale) in SENS.items():
        ds = runs[tag].sel(time=slice(*GATE_SPAN))
        ref = era.sel(time=slice(*GATE_SPAN))
        row = {"run": tag, "evap_res_scale": scale,
               "land_E_mm_day": land_mean(ds["evspsbl"].mean("time"), land) * SEC_PER_DAY,
               "land_tas_bias_K": land_mean(ds["tas"].mean("time") - ref["tas"].mean("time"), land)}
        row |= headline_metrics(ds, ref, GATE_SPAN)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)
    print(pd.read_csv(out / "headline.csv").pivot(index="metric", columns="run", values="value").round(3))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
