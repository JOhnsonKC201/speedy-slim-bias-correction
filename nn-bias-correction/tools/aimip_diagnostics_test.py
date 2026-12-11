"""Tests for tools/aimip_diagnostics.py: putting runs on one grid."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aimip_diagnostics import on_common_grid  # noqa: E402


def _run(lat_shift: float = 0.0) -> xr.Dataset:
    lat = np.linspace(-80.0, 80.0, 6) + lat_shift
    lon = np.arange(0.0, 360.0, 60.0)
    data = np.ones((2, lat.size, lon.size))
    return xr.Dataset({"tas": (("time", "lat", "lon"), data)},
                      coords={"time": [0, 1], "lat": lat, "lon": lon})


class OnCommonGridTest(unittest.TestCase):
    def test_last_bit_difference_no_longer_drops_rows(self):
        # Runs from different code paths differ in the last bits of lat.
        runs = {"slab": _run(), "slim": _run(lat_shift=7e-15)}
        self.assertLess((runs["slim"]["tas"] - runs["slab"]["tas"]).sizes["lat"], 6)
        fixed = on_common_grid(runs)
        diff = fixed["slim"]["tas"] - fixed["slab"]["tas"]
        self.assertEqual(diff.sizes["lat"], 6)
        np.testing.assert_array_equal(fixed["slim"].lat, fixed["slab"].lat)

    def test_refuses_a_different_grid(self):
        runs = {"a": _run(), "b": _run(lat_shift=0.5)}
        with self.assertRaises(ValueError):
            on_common_grid(runs)


if __name__ == "__main__":
    unittest.main()
