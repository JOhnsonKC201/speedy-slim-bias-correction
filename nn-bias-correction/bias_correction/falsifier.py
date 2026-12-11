"""The preregistered falsifier of the water-constraint retrain (EXPERIMENT.md).

Three clauses, any one of which falsifies the claim for a constrained arm:

1. its 1979-2014 global precipitation is below 90% of plain slab-land
   SPEEDY's at either seed;
2. its time-mean global positivity add-back (cap_water_flux) exceeds
   0.05 mm/day at either seed;
3. it beats plain on fewer than 3 of the 5 headline metrics by more than the
   seed spread at both seeds.

The headline metrics are cos-latitude weighted RMS of the 1979-2014 time-mean
bias against ERA5 monthly means: near-surface air temperature (annual, DJF,
JJA), T at 500 hPa and q at 700 hPa. The seed spread of a metric is the
absolute difference between seeds 0 and 7 of the same arm (noise_floor in
EXPERIMENT.md).

Precipitation of a ``rain`` arm is SPEEDY's own ``pr`` plus the term's
``term_rain``: the term's rain reaches the ground like any other.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import xarray as xr

SPAN = ("1979-01", "2014-12")
P_FRACTION_FLOOR = 0.90
CAP_LIMIT_MM_DAY = 0.05
MIN_WINS = 3
KG_M2_S_TO_MM_DAY = 86400.0
SEASONS = {"annual": None, "DJF": (12, 1, 2), "JJA": (6, 7, 8)}
# (name, variable, season); hus700 and ERA5 share units, as in
# tools/aimip_diagnostics.py.
HEADLINE = (("tas_annual", "tas", "annual"), ("tas_DJF", "tas", "DJF"),
            ("tas_JJA", "tas", "JJA"), ("ta500", "ta500", "annual"),
            ("hus700", "hus700", "annual"))


def _weights(field: xr.DataArray) -> xr.DataArray:
    return np.cos(np.deg2rad(field.lat)) * xr.ones_like(field)


def _season(da: xr.DataArray, season: str) -> xr.DataArray:
    months = SEASONS[season]
    if months is None:
        return da
    return da.sel(time=da.time.dt.month.isin(months))


def headline_metrics(run: xr.Dataset, era: xr.Dataset,
                     span: tuple[str, str] = SPAN) -> dict[str, float]:
    """RMS of the time-mean bias for each headline metric over ``span``."""
    out = {}
    for name, var, season in HEADLINE:
        model = _season(run[var].sel(time=slice(*span)), season).mean("time")
        ref = _season(era[var].sel(time=slice(*span)), season).mean("time")
        diff = model - ref
        out[name] = float(np.sqrt((diff ** 2).weighted(_weights(diff)).mean()))
    return out


def global_mean_mm_day(run: xr.Dataset, var: str,
                       span: tuple[str, str] = SPAN) -> float:
    """Cos-latitude global time mean of a kg m-2 s-1 field, in mm/day."""
    field = run[var].sel(time=slice(*span)).mean("time")
    return float(field.weighted(_weights(field)).mean()) * KG_M2_S_TO_MM_DAY


def total_precip(run: xr.Dataset, span: tuple[str, str] = SPAN) -> float:
    """Global precipitation in mm/day, the term's own rain included."""
    p = global_mean_mm_day(run, "pr", span)
    if "term_rain" in run:
        p += global_mean_mm_day(run, "term_rain", span)
    return p


def wins_over_plain(plain: Mapping[str, float], seed0: Mapping[str, float],
                    seed7: Mapping[str, float]) -> dict[str, dict]:
    """Per metric: seed spread, improvement at each seed, and whether each
    seed beats plain by more than the spread (lower RMS is better)."""
    table = {}
    for name in plain:
        spread = abs(seed0[name] - seed7[name])
        gain0, gain7 = plain[name] - seed0[name], plain[name] - seed7[name]
        table[name] = {"spread": spread, "gain_s0": gain0, "gain_s7": gain7,
                       "beats_s0": gain0 > spread, "beats_s7": gain7 > spread}
    return table


def verdict(plain_p: float, p_by_seed: Mapping[int, float],
            cap_by_seed: Mapping[int, float],
            wins: Mapping[str, dict]) -> dict[str, object]:
    """Which falsifier clauses fire for one arm."""
    both = sum(w["beats_s0"] and w["beats_s7"] for w in wins.values())
    clauses = {
        "1_precip_below_90pct": any(p < P_FRACTION_FLOOR * plain_p
                                    for p in p_by_seed.values()),
        "2_cap_above_limit": any(c > CAP_LIMIT_MM_DAY
                                 for c in cap_by_seed.values()),
        "3_fewer_than_3_wins": both < MIN_WINS,
    }
    return {"clauses": clauses, "wins_both_seeds": both,
            "falsified": any(clauses.values())}
