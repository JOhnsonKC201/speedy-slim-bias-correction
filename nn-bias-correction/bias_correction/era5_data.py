"""ERA5-on-the-model-grid loading for the bias-correction trainers.

The offline notebook carried this regrid inline; online training needs the same preprocessing
at 6-hourly cadence (the online targets live at sub-daily lead times), so the
shared piece is promoted here rather than copied a third time. Notebook 07
keeps its inline copy deliberately: it documents the offline run exactly as it was
executed.

Everything returns **project units**: u, v in m/s, T in K, and specific
humidity in g/kg. These are the units of the cache, the training targets and
the network. ERA5 stores q in kg/kg and so, since jax-gcm #666, does the
model's PhysicsState; ``nn_bias_correction.TERM_Q_PER_STATE_Q`` is the one
factor between them, applied wherever a model state meets project data (the
nudging target, the cached states, the training losses). Mixing the two
silently relaxes or scores the model against 1000 times the intended humidity.

The regrid is intentionally simple, matching the offline run: horizontal interpolation
onto the model lon/lat (in degrees), and a log-pressure vertical remap onto
``sigma * p0`` with a single reference surface pressure. Per-column surface
pressure is a later refinement.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import xarray as xr

from jcm.data.bc.interpolate_ozone import vertical_interp_log_p

# NOTE the trailing date: this store ends on 10 January 2023, so 2023 holds
# only 40 six-hourly slots and the last COMPLETE year is 2022. Requesting a
# full year beyond that returns a short axis rather than an error, which is
# why era5_cache.build_year checks the slot count explicitly.
WB2_URL = ("gs://weatherbench2/datasets/era5/"
           "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr")
VARS_3D = ("u_wind", "v_wind", "temperature", "specific_humidity")
P0 = 1.0e5  # Pa, reference surface pressure for the sigma -> pressure map

# The WB2 zarr is 6-hourly; cadences are expressed in these source steps.
_SOURCE_HOURS = 6

# Days of ERA5 cached per calendar year: the first 365 days from 00 UTC on
# 1 January, on the real Gregorian calendar. jax-gcm v3 (#878) runs on that
# calendar, so 29 February is kept and a leap year's 31 December is simply not
# cached. Every cached year then holds the same number of slots and saved
# frames, which is what lets the frame and slot arithmetic in era5_cache and
# multiyear be shared across years, while every sample keeps its true date.
DAYS_PER_CACHED_YEAR = 365


def cadence_slicing(cadence_hours: int, n_days: int) -> tuple[int, int]:
    """Slot arithmetic for sampling the 6-hourly source at ``cadence_hours``.

    Kept as a pure function because notebook 08's target-slot indexing
    depends on it lining up with the loaded time axis: a change here that
    is not mirrored there mis-pairs rollout ends with ERA5 targets.

    Returns:
        ``(stride, n_slices)``: take every ``stride``-th source slot,
        ``n_slices`` of them covering ``n_days``.

    """
    if cadence_hours % _SOURCE_HOURS:
        raise ValueError(f"cadence_hours must be a multiple of {_SOURCE_HOURS}")
    stride = cadence_hours // _SOURCE_HOURS
    per_day = 24 // _SOURCE_HOURS
    return stride, n_days * per_day


def era5_ds_to_model_grid(ds: xr.Dataset, coords) -> dict[str, np.ndarray]:
    """Regrid an ERA5-convention dataset onto the model grid.

    Args:
        ds: dataset with variables :data:`VARS_3D` on
            ``(time, level, lat, lon)``; ``level`` in hPa, ``lat``/``lon`` in
            degrees, humidity in kg/kg (raw ERA5 conventions).
        coords: model CoordinateSystem.

    Returns:
        ``{name: (ntime, nlev, nlon, nlat) ndarray}`` in model-state units.

    """
    lat_deg = np.degrees(np.asarray(coords.horizontal.latitudes))
    lon_deg = np.degrees(np.asarray(coords.horizontal.longitudes))

    # Longitude is periodic (0 == 360), but xarray's interp treats it as a
    # bounded axis and would linearly EXTRAPOLATE past the last source
    # longitude, corrupting the model columns near the seam (e.g. the T31
    # 356.25 column against WB2's last source lon 354.375). Append a cyclic
    # point carrying the first column's values at lon0 + 360 so the seam
    # interpolates by wrapping. fill_value stays for latitude, where the
    # Gaussian grid can poke marginally past the source cell centers.
    src = ds[list(VARS_3D)]
    wrap = src.isel(lon=0).assign_coords(lon=float(src.lon[0]) + 360.0)
    src = xr.concat([src, wrap], dim="lon")
    horiz = src.interp({"lat": lat_deg, "lon": lon_deg},
                       kwargs={"fill_value": "extrapolate"})

    p_src = np.asarray(ds.level.values) * 100.0          # hPa -> Pa
    p_tgt = np.asarray(coords.vertical.centers) * P0     # sigma * p0
    fields = {}
    for v in VARS_3D:
        a = np.asarray(horiz[v].transpose("time", "level", "lon", "lat").values)
        fields[v] = vertical_interp_log_p(a, p_src, p_tgt)

    # kg/kg -> g/kg, the PhysicsState convention (see module docstring).
    fields["specific_humidity"] = fields["specific_humidity"] * 1000.0
    return fields


def times_to_seconds(times) -> np.ndarray:
    """Time coordinate values -> seconds since 1970, the TimeSeries clock."""
    seconds = (pd.DatetimeIndex(np.asarray(times))
               - pd.Timestamp("1970-01-01")).total_seconds().to_numpy()
    return np.asarray(seconds, dtype=float)


def _resolve_era5_url(url):
    """Caller arg wins; else the JCM_ERA5_URL env var; else the default store."""
    return url if url is not None else os.environ.get("JCM_ERA5_URL", WB2_URL)


def _open_kwargs(url):
    """gs:// needs the anonymous gcsfs token; a local path must NOT get it."""
    if url.startswith("gs://"):
        return {"consolidated": True, "storage_options": {"token": "anon"}}
    return {"consolidated": None, "storage_options": None}


def _open_era5(url: str | None) -> xr.Dataset:
    """Open the source store and rename its axes/fields to model conventions."""
    url = _resolve_era5_url(url)
    era5 = xr.open_zarr(url, **_open_kwargs(url))
    return era5.rename({"latitude": "lat", "longitude": "lon",
                        "u_component_of_wind": "u_wind",
                        "v_component_of_wind": "v_wind"})


def seconds_to_datetime64(seconds) -> np.ndarray:
    """Seconds since 1970 -> ``datetime64[s]``, the form ``make_time_series`` takes.

    jax-gcm v3 builds a ``TimeSeries`` axis from exact whole-second dates, so
    the cached float clock is rounded to the second here rather than handed
    over as floats.
    """
    whole = np.round(np.asarray(seconds, dtype=np.float64)).astype(np.int64)
    return whole.astype("datetime64[s]")


def _check_uniform_cadence(seconds: np.ndarray, cadence_hours: int,
                           label) -> None:
    """Raise if the loaded axis has a gap or a duplicate.

    Every slot index in this project is converted to a time by multiplying by
    the cadence, so a store with a missing 6-hourly slot would shift every
    later label by six hours without any error.
    """
    if len(seconds) > 1 and not np.all(np.diff(seconds) == cadence_hours * 3600.0):
        raise ValueError(f"{label}: ERA5 axis is not uniformly "
                         f"{cadence_hours}-hourly; the store has a gap")


def check_year_is_complete(n_got: int, n_days: int, cadence_hours: int,
                           year: int) -> None:
    """Raise if the source returned fewer samples than ``n_days`` needs.

    The WeatherBench2 store ends part way through its final year, so asking
    for a full year of 2023 quietly returns ten days. Nothing downstream
    errors on that: a nudged run would still execute all 365 days with a
    target that ran out, clamping to its last slot, and a stitched multi-year
    axis would silently stop being uniform. Both surface much later as
    unexplainable results, so the length is checked at the point of loading.
    """
    want = n_days * (24 // cadence_hours)
    if n_got != want:
        raise ValueError(
            f"{year}: source has {n_got} slots at {cadence_hours} h cadence, "
            f"expected {want} for {n_days} days. The store does not cover all "
            f"of {year}; drop it from the span.")


def _slice_from(era5: xr.Dataset, start: pd.Timestamp, n_days: int,
                cadence_hours: int, label):
    """``n_days`` of consecutive real-calendar slots from ``start``.

    Returns the sub-dataset and its true timestamps in seconds since 1970.
    """
    stride, n_slices = cadence_slicing(cadence_hours, n_days)
    sub = era5.sel(time=slice(start, None)).isel(time=slice(0, n_slices, stride))
    check_year_is_complete(sub.sizes["time"], n_days, cadence_hours, label)
    seconds = times_to_seconds(sub.time.values)
    first = (start - pd.Timestamp("1970-01-01")).total_seconds()
    if seconds[0] != first:
        raise ValueError(f"{label}: ERA5 store has no slot at {start}")
    _check_uniform_cadence(seconds, cadence_hours, label)
    return sub, seconds


def load_era5(coords, year: int, n_days: int, *,
              cadence_hours: int = 6, url: str | None = None):
    """Stream ERA5 u, v, T, q for one year onto the model grid.

    The axis is the real Gregorian calendar, matching jax-gcm v3's clock: 29
    February is kept, and each sample is labelled with its true timestamp.
    (Before v3 the model ran a 365-day calendar, so the leap day was dropped
    and the axis was a synthetic 365-day clock. On v3 that synthetic clock
    would put every sample after 28 February of a leap year one day away from
    the model date it is compared with.)

    Args:
        coords: model CoordinateSystem.
        year: calendar year to load.
        n_days: number of days from 00 UTC on 1 January, at most the length
            of the year (365, or 366 in a leap year).
        cadence_hours: sampling cadence; must be a multiple of the source's
            6 h (6 for online targets, 24 reproduces the offline daily slices).
        url: zarr store; defaults to the JCM_ERA5_URL env var, else the
            64x32 WeatherBench2 store (anonymous). Local paths open without
            the gcsfs anon token.

    Returns:
        ``(fields, time_seconds)`` where ``fields[name]`` is
        ``(nt, nlev, nlon, nlat)`` in project units (q in g/kg) and
        ``time_seconds`` is the true sample time in seconds since 1970.

    """
    days_in_year = 366 if pd.Timestamp(f"{year}-01-01").is_leap_year else 365
    if n_days > days_in_year:
        raise ValueError(f"{year} has {days_in_year} days; asked for {n_days}. "
                         f"Use load_era5_span to cross a year boundary.")
    sub, seconds = _slice_from(_open_era5(url), pd.Timestamp(f"{year}-01-01"),
                               n_days, cadence_hours, year)
    return era5_ds_to_model_grid(sub, coords), seconds


def load_era5_span(coords, start_year: int, n_days: int, *,
                   cadence_hours: int = 6, url: str | None = None):
    """Stream ERA5 across consecutive years onto the model grid.

    :func:`load_era5` covers one calendar year, but a 450-day eval crosses a
    year boundary and multi-year training spans many. The span is one
    contiguous stretch of the real calendar from 1 January of ``start_year``,
    so it needs no stitching: day 365 of a span that starts in a leap year is
    31 December, exactly as the v3 model clock counts it.

    Everything is concatenated in memory, so this suits spans of a few years.
    A two-decade span is ~17 GB on the T31 grid and needs an on-disk cache
    instead.

    Args:
        coords: model CoordinateSystem.
        start_year: calendar year of the first sample (1 January).
        n_days: total days to load, spilling into later years as needed.
        cadence_hours: sampling cadence, as :func:`load_era5`.
        url: zarr store, as :func:`load_era5`.

    Returns:
        ``(fields, time_seconds)``, same layout as :func:`load_era5`.

    """
    sub, seconds = _slice_from(_open_era5(url),
                               pd.Timestamp(f"{start_year}-01-01"),
                               int(n_days), cadence_hours, start_year)
    return era5_ds_to_model_grid(sub, coords), seconds
