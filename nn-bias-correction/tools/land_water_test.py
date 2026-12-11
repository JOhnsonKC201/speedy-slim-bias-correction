"""Tests for tools/land_water.py."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from land_water import SEC_PER_DAY, land_water  # noqa: E402


def _run(with_slim: bool) -> xr.Dataset:
    time = pd.date_range("1979-01-01", "2014-12-01", freq="MS")
    lat, lon = np.array([-30.0, 30.0]), np.array([0.0, 180.0])
    shape = (time.size, lat.size, lon.size)
    years = (time.year.values - 1979)[:, None, None] * np.ones(shape)
    data = {"pr": np.full(shape, 3.0 / SEC_PER_DAY),
            "evspsbl": np.full(shape, 2.0 / SEC_PER_DAY)}
    if with_slim:
        data["evspsbl_land"] = np.full(shape, 1.5 / SEC_PER_DAY)
        data["mrro"] = np.full(shape, (1.5 - 4.0 / 3652.5) / SEC_PER_DAY)
        data["mrsob"] = 100.0 + 0.4 * years          # 4 kg/m2 per decade
        data["snw"] = np.zeros(shape)
    return xr.Dataset({k: (("time", "lat", "lon"), v) for k, v in data.items()},
                      coords={"time": time, "lat": lat, "lon": lon})


class LandWaterTest(unittest.TestCase):
    def setUp(self):
        mask = xr.DataArray(np.ones((2, 2)), dims=("lat", "lon"),
                            coords={"lat": [-30.0, 30.0], "lon": [0.0, 180.0]})
        self.table = land_water({"slab": _run(False), "slim": _run(True)},
                                {"land": mask}).set_index("run")

    def test_slim_run_gets_runoff_storage_and_trend(self):
        row = self.table.loc["slim"]
        # 3 - 1.5 - runoff equals the bucket's 4 kg/m2 per decade: closed.
        self.assertAlmostEqual(row["budget_residual"], 0.0, places=6)
        self.assertAlmostEqual(row["soil_water_trend_per_decade"], 4.0, places=6)
        self.assertAlmostEqual(row["snow"], 0.0)

    def test_slab_run_gets_fluxes_only(self):
        row = self.table.loc["slab"]
        self.assertAlmostEqual(row["P"] - row["E"], 1.0, places=6)
        self.assertTrue(np.isnan(row["soil_water"]))

    def test_periods_without_data_are_skipped(self):
        self.assertEqual(set(self.table["period"]), {"1979-2014 train"})


if __name__ == "__main__":
    unittest.main()
