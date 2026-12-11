"""Tests for the WeatherBench 2 deterministic metrics.

The definitions follow WB2 (Rasp et al. 2024, section 4.3): area-weighted
spatial means, RMSE as the square root of the MSE averaged over
initialisations, and ACC computed per initialisation from anomalies against a
climatology, then averaged.
"""

import unittest

import numpy as np
import xarray as xr

from bias_correction.wb2_scoring import (acc_by_lead, lat_weights, mse_per_init,
                                         rmse_by_lead)

LAT = np.linspace(-87.1875, 87.1875, 32)   # the WB2 64x32 equiangular grid
LON = np.arange(64) * 5.625


def _field(values_by_init):
    """(time, prediction_timedelta, longitude, latitude) with given per-init fill."""
    shape = (len(values_by_init), 2, LON.size, LAT.size)
    data = np.broadcast_to(
        np.asarray(values_by_init, dtype=float)[:, None, None, None], shape)
    return xr.DataArray(np.array(data),
                        dims=("time", "prediction_timedelta", "longitude",
                              "latitude"),
                        coords={"latitude": LAT, "longitude": LON,
                                "prediction_timedelta": [6, 12]})


class TestLatWeights(unittest.TestCase):

    def test_mean_one_symmetric_and_largest_at_the_equator(self):
        w = lat_weights(LAT)
        self.assertAlmostEqual(float(w.mean()), 1.0, places=12)
        np.testing.assert_allclose(w, w[::-1], rtol=1e-12)
        self.assertGreater(w[15], 10 * w[0])

    def test_matches_band_area(self):
        # Each weight is proportional to sin(upper edge) - sin(lower edge).
        w = lat_weights(LAT)
        edges = np.deg2rad(np.clip(np.r_[LAT - 2.8125, LAT[-1] + 2.8125],
                                   -90, 90))
        band = np.sin(edges[1:]) - np.sin(edges[:-1])
        np.testing.assert_allclose(w, band / band.mean(), rtol=1e-12)


class TestRmse(unittest.TestCase):

    def test_zero_for_a_perfect_forecast(self):
        truth = _field([1.0, 2.0, 3.0]) + np.random.default_rng(0).normal(
            size=(3, 2, 64, 32))
        np.testing.assert_allclose(rmse_by_lead(truth, truth).values, 0.0)

    def test_root_is_taken_after_the_mean_over_initialisations(self):
        # Errors of 1 and 3 in two initialisations: sqrt((1 + 9) / 2), not 2.
        err = rmse_by_lead(_field([1.0, 3.0]), _field([0.0, 0.0]))
        np.testing.assert_allclose(err.values, np.sqrt(5.0))
        self.assertEqual(err.dims, ("prediction_timedelta",))

    def test_a_diverged_forecast_is_not_averaged_away(self):
        # xarray skips NaN by default; a forecast that blew up must make the
        # score NaN rather than quietly leave the average.
        fc = _field([1.0, 1.0, 1.0, 1.0])
        fc[2] = np.nan
        self.assertTrue(np.isnan(rmse_by_lead(fc, _field([0.0] * 4)).values).all())
        part = _field([1.0, 1.0])
        part[0, 0, 0, 0] = np.nan
        self.assertTrue(np.isnan(rmse_by_lead(part, _field([0.0, 0.0])).values[0]))

    def test_per_init_mse_keeps_initialisations_so_chunks_can_be_pooled(self):
        # Scoring in chunks of initialisations and pooling the per-init MSE
        # must give the same RMSE as scoring all of them at once.
        rng = np.random.default_rng(2)
        fc = _field([0.0] * 6) + rng.normal(size=(6, 2, 64, 32))
        truth = _field([0.0] * 6)
        mse = mse_per_init(fc, truth)
        self.assertEqual(mse.dims, ("time", "prediction_timedelta"))
        pooled = np.sqrt(xr.concat([mse_per_init(fc[:4], truth[:4]),
                                    mse_per_init(fc[4:], truth[4:])],
                                   "time").mean("time"))
        np.testing.assert_allclose(pooled.values,
                                   rmse_by_lead(fc, truth).values, rtol=1e-12)


class TestAcc(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(1)
        self.clim = _field([0.0, 0.0])
        self.truth = self.clim + rng.normal(size=(2, 2, 64, 32))

    def test_one_for_a_perfect_forecast(self):
        np.testing.assert_allclose(
            acc_by_lead(self.truth, self.truth, self.clim).values, 1.0)

    def test_blind_to_anomaly_amplitude_and_signed(self):
        anom = self.truth - self.clim
        np.testing.assert_allclose(
            acc_by_lead(self.clim + 2.0 * anom, self.truth, self.clim).values,
            1.0)
        np.testing.assert_allclose(
            acc_by_lead(self.clim - anom, self.truth, self.clim).values, -1.0)


if __name__ == "__main__":
    unittest.main()
