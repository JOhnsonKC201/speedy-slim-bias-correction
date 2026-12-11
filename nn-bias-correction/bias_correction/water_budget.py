"""Area-mean water budget (precipitation, evaporation, P - E) of monthly output.

In a steady climate the global mean of P - E is zero: every kilogram of water
that evaporates comes down as rain or snow. A bias-correction term that
removes humidity directly breaks this, and shows up as P well below E (the
November 2026 AIMIP runs: plain SPEEDY P 2.77 = E 2.77 mm/day, the terms
P 0.3 against E 3.1 to 3.5). This module is the check every run gets.

Inputs are the monthly means written by tools/run_aimip.py: ``pr`` and
``evspsbl`` in kg m-2 s-1, positive down and up respectively. Areas are
cos(latitude) weighted, the same convention as tools/aimip_diagnostics.py.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import xarray as xr

# 1 kg m-2 of water is a 1 mm layer, so kg m-2 s-1 to mm/day is s per day.
KG_M2_S_TO_MM_DAY = 86400.0

# Extra columns, filled when the run wrote them (tools/run_aimip.py, Dec 2026)
# and NaN otherwise so tables from old and new runs line up: the term's own
# UNconstrained column water source (negative = it removes water) and the
# water jax-gcm's positivity cap adds back.
OPTIONAL_SOURCES = {"term_source": "term_water_flux",
                    "cap_source": "cap_water_flux",
                    "term_rain": "term_rain"}


def _area_mean(da: xr.DataArray, mask: xr.DataArray | None) -> float:
    w = np.cos(np.deg2rad(da.lat)) * xr.ones_like(da.isel(time=0, drop=True))
    if mask is not None:
        w = w.where(mask, 0.0)
    return float(da.mean("time").weighted(w.fillna(0.0)).mean(("lat", "lon")))


def water_budget(ds: xr.Dataset,
                 masks: Mapping[str, xr.DataArray | None],
                 spans: Mapping[str, tuple[str, str]]) -> pd.DataFrame:
    """P, E and P - E in mm/day for every (period, region) pair.

    Also ``term_source``, ``cap_source`` and ``term_rain`` (see
    :data:`OPTIONAL_SOURCES`). ``P`` is SPEEDY's own precipitation;
    ``P_minus_E`` adds ``term_rain`` to it when present.

    ``masks`` maps a region name to a boolean (lat, lon) mask, or ``None`` for
    the whole globe. ``spans`` maps a period name to an inclusive
    (start, end) slice of the time axis, e.g. ``("1979-01", "1980-12")``.
    """
    for var in ("pr", "evspsbl"):
        if var not in ds:
            raise KeyError(
                f"{var!r} missing: the water budget needs both pr and evspsbl "
                "(runs written before commit 2d304a0 have no evspsbl)")
    rows = []
    for period, (start, end) in spans.items():
        sub = ds.sel(time=slice(start, end))
        for region, mask in masks.items():
            p = _area_mean(sub["pr"], mask) * KG_M2_S_TO_MM_DAY
            e = _area_mean(sub["evspsbl"], mask) * KG_M2_S_TO_MM_DAY
            row = {"period": period, "region": region, "P": p, "E": e}
            for col, var in OPTIONAL_SOURCES.items():
                row[col] = (_area_mean(sub[var], mask) * KG_M2_S_TO_MM_DAY
                            if var in sub else np.nan)
            # The rain a `rain`-constrained term makes is precipitation too,
            # though SPEEDY's pr does not include it.
            rain = 0.0 if np.isnan(row["term_rain"]) else row["term_rain"]
            row["P_minus_E"] = p + rain - e
            rows.append(row)
    return pd.DataFrame(rows)
