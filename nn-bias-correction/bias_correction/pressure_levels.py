"""Model output on pressure levels, for WeatherBench 2 and AIMIP.

SPEEDY runs on eight sigma levels (p = sigma * ps). Both benchmarks score
fields on fixed pressure levels, so each column is interpolated from its own
level pressures to the targets, in log-pressure:

* Between the two levels that bracket a target, every field is linear in
  ln p. Geopotential also gets the hydrostatic curvature: dZ/d(ln p) = -R Tv,
  and Tv changes across a layer, so Z is a parabola in ln p rather than a
  line. Taking ERA5's own states through this path, the straight line alone
  leaves Z500 about 120 m2/s2 RMS off ERA5 (SPEEDY's layers are thick), which
  is a sixth of a one-day forecast's error. The parabola still passes
  through both level values.
* Beyond the column (below the lowest level: 1000 hPa almost everywhere,
  850 hPa over high ground), temperature continues the edge layer's ln p
  gradient, roughly as ERA5 extrapolates below ground, and the same parabola
  carries geopotential on with it: if the model's Z and Tv are hydrostatic,
  its slope at the edge level is -R Tv there, so Z stays consistent with the
  extrapolated temperature. A straight line would treat the air below as
  isothermal (170 m off at 850 hPa under a 600 hPa surface, against 5 m).
  Winds and humidity hold the edge level's value; against ERA5 that is much
  closer for the winds (u850 RMS 2.2 against 4.0 m/s where ps < 850 hPa)
  and no worse for humidity.

Humidity must be in kg/kg, which jax-gcm writes since #666.
"""

from __future__ import annotations

from typing import Sequence

import jcm.constants as jc
import numpy as np
import xarray as xr

DEFAULT_VARIABLES = ("temperature", "specific_humidity", "u_wind", "v_wind",
                     "geopotential")
# Fields that keep the edge layer's ln p gradient beyond the column; the rest
# hold the edge level's value.
GRADIENT_BEYOND = ("temperature", "geopotential")
MAX_Q_KG_PER_KG = 0.05          # wetter than any real air: the field is in g/kg
# Written into output files. Change it whenever the interpolation changes, so
# a file made the old way is never resumed or scored as if it were new.
METHOD = "log-p, hydrostatic geopotential, u v q held below the column (2026-10-30)"


def sigma_to_pressure(ds: xr.Dataset, levels_hpa: Sequence[float],
                      variables: Sequence[str] = DEFAULT_VARIABLES
                      ) -> xr.Dataset:
    """Interpolate model output from sigma levels to pressure levels.

    Args:
        ds: ``ModelPredictions.to_xarray`` output. Each variable is
            ``(..., level, lon, lat)`` with ``level`` holding sigma, and
            ``normalized_surface_pressure`` is ``ps / p0`` on ``(..., lon, lat)``.
            Geopotential also needs ``temperature`` and ``specific_humidity``.
        levels_hpa: target pressures in hPa, any order.
        variables: which 3D variables to interpolate.

    Returns:
        Dataset of ``variables`` with ``level`` replaced by the targets in hPa,
        ascending; every other dimension and coordinate is kept.
    """
    ds = ds.sortby("level")                       # sigma ascending, top first
    targets = np.sort(np.asarray(levels_hpa, dtype=float))
    ps = ds["normalized_surface_pressure"] * jc.p0                # (..., lon, lat)
    order = (*ps.dims[:-2], "level", *ps.dims[-2:])
    axis = len(ps.dims) - 2

    # ln sigma at each target in each column, (..., target, lon, lat), and the
    # model levels that bracket it: `up` above (smaller sigma), up + 1 below.
    log_sigma = np.log(ds["level"].values.astype(float))
    x = (xr.DataArray(np.log(targets * 100.0), dims="level") - np.log(ps)
         ).transpose(*order).values
    up = np.clip(np.searchsorted(log_sigma, x) - 1, 0, log_sigma.size - 2)
    thickness = log_sigma[up + 1] - log_sigma[up]
    w = (x - log_sigma[up]) / thickness           # 0 at `up`, 1 at `up + 1`

    def bracket(name):
        values = ds[name].transpose(*order).values.astype(float)
        return (np.take_along_axis(values, up, axis=axis),
                np.take_along_axis(values, up + 1, axis=axis))

    out = {}
    for name in variables:
        a, b = bracket(name)
        weight = w if name in GRADIENT_BEYOND else np.clip(w, 0.0, 1.0)
        values = a + weight * (b - a)
        if name == "geopotential":
            tv_a, tv_b = _virtual_temperature(ds, bracket)
            curvature = 0.5 * jc.rd * (tv_b - tv_a) * thickness * w * (1.0 - w)
            values = values + curvature
        out[name] = (order, values, ds[name].attrs)

    # Anything else along the sigma axis (to_xarray adds hybrid_a_full and
    # friends) describes the old levels, so it is left behind.
    coords = {c: ds[c] for c in ds.coords if "level" not in ds[c].dims}
    coords["level"] = ("level", targets, {"units": "hPa"})
    return xr.Dataset(out, coords=coords)


def _virtual_temperature(ds, bracket):
    """Tv at the two levels bracketing each target, from T and q in kg/kg."""
    if float(ds["specific_humidity"].max()) > MAX_Q_KG_PER_KG:
        raise ValueError("specific_humidity looks like g/kg; sigma_to_pressure "
                         "needs kg/kg, which jax-gcm writes since #666")
    (t_a, t_b), (q_a, q_b) = bracket("temperature"), bracket("specific_humidity")
    return t_a * (1.0 + jc.vtmpc1 * q_a), t_b * (1.0 + jc.vtmpc1 * q_b)
