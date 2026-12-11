"""WeatherBench 2 deterministic metrics, for scoring JCM forecasts.

Follows the WB2 definitions (Rasp et al. 2024, section 4.3) so that the
numbers can sit next to the published ``benchmark_results`` files:

* spatial means are area-weighted, each latitude row weighted by the area of
  its band, normalised to mean 1;
* RMSE is the square root of the MSE averaged over initialisations (not the
  mean of per-initialisation RMSEs);
* ACC is computed per initialisation from anomalies against a climatology at
  the valid time, then averaged over initialisations.

The weatherbench2 package itself pulls in Apache Beam and is not needed for
this; the pipeline is checked against WB2 instead by reproducing its published
persistence and climatology scores (tools/score_forecasts.py).

Arrays are ``(time, prediction_timedelta, longitude, latitude)``, where
``time`` is the initialisation.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

SPACE = ("longitude", "latitude")


def lat_weights(latitudes_deg) -> np.ndarray:
    """Area weights for an equiangular latitude axis, normalised to mean 1.

    Cell edges sit halfway between the centres (clipped at the poles), so each
    weight is proportional to ``sin(upper edge) - sin(lower edge)``.
    """
    lat = np.asarray(latitudes_deg, dtype=float)
    half = abs(lat[1] - lat[0]) / 2.0
    upper = np.deg2rad(np.clip(lat + half, -90.0, 90.0))
    lower = np.deg2rad(np.clip(lat - half, -90.0, 90.0))
    band = np.abs(np.sin(upper) - np.sin(lower))
    return band / band.mean()


def _spatial_mean(da: xr.DataArray) -> xr.DataArray:
    w = xr.DataArray(lat_weights(da["latitude"].values), dims="latitude",
                     coords={"latitude": da["latitude"]})
    return (da * w).mean(SPACE, skipna=False)


def mse_per_init(forecast: xr.DataArray, truth: xr.DataArray) -> xr.DataArray:
    """Area-weighted MSE of each initialisation at each lead: (time, lead)."""
    return _spatial_mean((forecast - truth) ** 2)


def acc_per_init(forecast: xr.DataArray, truth: xr.DataArray,
                 climatology: xr.DataArray) -> xr.DataArray:
    """Anomaly correlation of each initialisation at each lead: (time, lead).

    ``climatology`` must already be at each forecast's valid time, i.e. the
    same shape as ``forecast``. Anomalies are not re-centred, as in WB2.
    """
    fa = forecast - climatology
    ta = truth - climatology
    return _spatial_mean(fa * ta) / np.sqrt(
        _spatial_mean(fa ** 2) * _spatial_mean(ta ** 2))


def rmse_by_lead(forecast: xr.DataArray, truth: xr.DataArray) -> xr.DataArray:
    """WB2 RMSE per lead time: sqrt of the init-averaged area-weighted MSE."""
    return np.sqrt(mse_per_init(forecast, truth).mean("time", skipna=False))


def acc_by_lead(forecast: xr.DataArray, truth: xr.DataArray,
                climatology: xr.DataArray) -> xr.DataArray:
    """WB2 anomaly correlation per lead time, averaged over initialisations."""
    return acc_per_init(forecast, truth, climatology).mean("time", skipna=False)
