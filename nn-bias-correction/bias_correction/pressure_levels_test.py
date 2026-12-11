"""Tests for sigma-to-pressure interpolation of model output.

Two analytic atmospheres. In an isothermal one the hypsometric equation makes
geopotential exactly linear in log-pressure, so interpolation and
extrapolation must both be exact. With a constant lapse rate geopotential is
curved in log-pressure, which is what the hydrostatic term is for: a straight
line misses Z500 by up to 150 m2/s2 on SPEEDY's levels.
"""

import unittest

import jcm.constants as jc
import numpy as np
import xarray as xr

from bias_correction.pressure_levels import sigma_to_pressure

SIGMA = np.array([0.95, 0.835, 0.685, 0.51, 0.34, 0.2, 0.095, 0.025])  # as written
PS = np.array([[[1.0e5, 0.85e5, 0.6e5]],
               [[1.01e5, 0.9e5, 0.7e5]]])                  # (time, lon, lat) in Pa
DIMS = ("time", "level", "lon", "lat")


def _run(temperature, geopotential, **extra):
    """A to_xarray-shaped dataset: 2 times, SPEEDY's levels surface-first."""
    fields = {"temperature": temperature, "geopotential": geopotential,
              "specific_humidity": np.zeros_like(temperature), **extra}
    return xr.Dataset(
        {**{k: (DIMS, v) for k, v in fields.items()},
         "normalized_surface_pressure": (("time", "lon", "lat"), PS / 1e5)},
        coords={"time": [0.0, 1.0], "level": SIGMA,
                "lon": [0.0], "lat": [-30.0, 0.0, 45.0]})


def _pressure():
    return SIGMA[None, :, None, None] * PS[:, None]          # (time, level, lon, lat)


def _isothermal_run(t_kelvin=250.0, z_surface=0.0):
    p = _pressure()
    z = z_surface + jc.rd * t_kelvin * np.log(PS[:, None] / p)
    return _run(np.full(p.shape, t_kelvin), z)


def _lapse_rate_geopotential(p, t_surface=288.0, lapse=0.0065):
    """Geopotential of a dry column whose temperature falls `lapse` K/m."""
    k = jc.rd * lapse / jc.grav
    ps = PS[:, None] if np.ndim(p) == 4 else PS[:, None, :, :]
    return jc.grav * t_surface / lapse * (1.0 - (p / ps) ** k)


def _lapse_rate_run(t_surface=288.0, lapse=0.0065):
    p = _pressure()
    k = jc.rd * lapse / jc.grav
    t = t_surface * (p / PS[:, None]) ** k
    return _run(t, _lapse_rate_geopotential(p, t_surface, lapse))


class TestSigmaToPressure(unittest.TestCase):

    def test_isothermal_geopotential_is_exact_inside_and_below_the_column(self):
        ds = _isothermal_run(z_surface=1000.0)
        targets = np.array([50.0, 250.0, 500.0, 850.0, 1000.0])
        out = sigma_to_pressure(ds, targets, variables=("geopotential",))
        expect = 1000.0 + jc.rd * 250.0 * np.log(
            PS[:, None] / (targets[None, :, None, None] * 100.0))
        np.testing.assert_allclose(out["geopotential"].values, expect, rtol=1e-5)

    def test_lapse_rate_geopotential_follows_the_hydrostatic_curve(self):
        # Inside the column a straight line in ln p is off by up to
        # 150 m2/s2 at 500 hPa; the hydrostatic parabola is within 3.
        ds = _lapse_rate_run()
        out = sigma_to_pressure(ds, [300.0, 500.0], variables=("geopotential",))
        targets = np.array([300.0, 500.0])[None, :, None, None] * 100.0
        np.testing.assert_allclose(out["geopotential"].values,
                                   _lapse_rate_geopotential(targets), atol=3.0)

    def test_below_ground_geopotential_stays_consistent_with_temperature(self):
        # 850 hPa under a 600 hPa surface: a straight line treats the air
        # below as isothermal and is 1700 m2/s2 off; the parabola is 50 off,
        # the error of extrapolating temperature linearly in ln p.
        ds = _lapse_rate_run()
        out = sigma_to_pressure(ds, [850.0], variables=("geopotential",))
        z = out["geopotential"].values[0, 0, 0, 2]
        exact = _lapse_rate_geopotential(np.full((2, 1, 1, 3), 85000.0))[0, 0, 0, 2]
        self.assertLess(abs(z - exact), 60.0)

    def test_winds_and_humidity_hold_the_lowest_level_below_ground(self):
        u = np.broadcast_to(np.log(SIGMA)[None, :, None, None] * 10.0,
                            _pressure().shape).copy()
        q = np.broadcast_to(np.linspace(0.012, 0.0, SIGMA.size)[None, :, None, None],
                            _pressure().shape).copy()
        ds = _isothermal_run()
        ds["u_wind"] = (DIMS, u)
        ds["specific_humidity"] = (DIMS, q)
        out = sigma_to_pressure(ds, [850.0], variables=("u_wind", "specific_humidity"))
        # Column 2 has ps = 600 hPa, so 850 hPa is below its lowest level.
        self.assertAlmostEqual(float(out["u_wind"][0, 0, 0, 2]), 10.0 * np.log(0.95))
        self.assertAlmostEqual(float(out["specific_humidity"][0, 0, 0, 2]), 0.012)

    def test_constant_field_stays_constant(self):
        ds = _isothermal_run(t_kelvin=231.5)
        out = sigma_to_pressure(ds, [100.0, 700.0, 1000.0],
                                variables=("temperature",))
        np.testing.assert_allclose(out["temperature"].values, 231.5, rtol=1e-6)

    def test_humidity_in_g_per_kg_is_refused(self):
        ds = _isothermal_run()
        ds["specific_humidity"] = ds["specific_humidity"] + 8.0
        with self.assertRaisesRegex(ValueError, "g/kg"):
            sigma_to_pressure(ds, [500.0], variables=("geopotential",))

    def test_level_axis_is_hpa_ascending_and_other_dims_are_kept(self):
        ds = _isothermal_run()
        out = sigma_to_pressure(ds, [850.0, 500.0], variables=("temperature",))
        np.testing.assert_array_equal(out["level"].values, [500.0, 850.0])
        self.assertEqual(out["level"].attrs["units"], "hPa")
        self.assertEqual(out["temperature"].dims, ds["temperature"].dims)
        np.testing.assert_array_equal(out["lat"].values, ds["lat"].values)

    def test_coordinates_on_the_sigma_axis_are_dropped(self):
        # to_xarray also writes hybrid_a_full and similar along the level
        # axis; they describe sigma levels and cannot ride along to hPa ones.
        ds = _isothermal_run()
        ds = ds.assign_coords(hybrid_a_full=("level", np.zeros(SIGMA.size)))
        out = sigma_to_pressure(ds, [500.0, 850.0], variables=("temperature",))
        self.assertNotIn("hybrid_a_full", out.coords)
        np.testing.assert_array_equal(out["time"].values, ds["time"].values)

    def test_source_level_order_does_not_matter(self):
        ds = _lapse_rate_run()
        flipped = ds.isel(level=slice(None, None, -1))
        a = sigma_to_pressure(ds, [300.0, 925.0], variables=("geopotential",))
        b = sigma_to_pressure(flipped, [300.0, 925.0],
                              variables=("geopotential",))
        np.testing.assert_allclose(a["geopotential"].values,
                                   b["geopotential"].values, rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
