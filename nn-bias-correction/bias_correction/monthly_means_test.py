"""Tests for the calendar-month accumulator used by tools/run_aimip.py."""
import unittest

import numpy as np
import xarray as xr

from bias_correction.monthly_means import MonthlyMeans, frame_midpoints


def daily_frames(first_day: str, n: int, value_fn) -> xr.Dataset:
    """``n`` one-day mean frames starting 00 UTC ``first_day``, stamped at the end."""
    lo = np.datetime64(first_day, "ns") + np.arange(n) * np.timedelta64(1, "D")
    hi = lo + np.timedelta64(1, "D")
    values = np.array([value_fn(i) for i in range(n)], dtype=float)
    return xr.Dataset(
        {"x": (("time", "lon"), np.repeat(values[:, None], 3, axis=1)),
         "time_bounds": (("time", "bounds"), np.stack([lo, hi], axis=1))},
        coords={"time": hi, "lon": [0.0, 1.0, 2.0]})


class TestFrameMidpoints(unittest.TestCase):

    def test_frame_ending_on_the_first_belongs_to_the_previous_month(self):
        # The frame covering 31 January is stamped 00 UTC 1 February.
        ds = daily_frames("2001-01-31", 1, lambda i: 0.0)
        mid = frame_midpoints(ds)
        self.assertEqual(mid.astype("datetime64[M]")[0], np.datetime64("2001-01"))

    def test_without_bounds_uses_the_stamp_spacing(self):
        ds = daily_frames("2001-01-30", 3, lambda i: 0.0).drop_vars("time_bounds")
        mid = frame_midpoints(ds)
        self.assertEqual(str(mid[0])[:19], "2001-01-30T12:00:00")


class TestMonthlyMeans(unittest.TestCase):

    def test_means_split_at_the_month_boundary_across_segments(self):
        acc = MonthlyMeans()
        # January = day index 0..30 (mean 15), February 2001 = 31..58 (mean 44.5),
        # fed in two segments whose seam falls mid-January.
        acc.add(daily_frames("2001-01-01", 10, lambda i: i))
        acc.add(daily_frames("2001-01-11", 49, lambda i: i + 10))
        out = acc.result()
        np.testing.assert_allclose(out["x"].isel(lon=0).values, [15.0, 44.5])
        self.assertEqual(list(out["n_frames"].values), [31, 28])
        self.assertTrue(bool(out["complete"].all()))
        self.assertEqual(str(out.time.values[1])[:10], "2001-02-01")

    def test_partial_month_is_flagged_not_hidden(self):
        acc = MonthlyMeans()
        acc.add(daily_frames("2024-02-01", 10, lambda i: 1.0))   # leap February
        out = acc.result()
        self.assertEqual(int(out["n_frames"][0]), 10)
        self.assertFalse(bool(out["complete"][0]))

    def test_leap_february_needs_29_frames(self):
        acc = MonthlyMeans()
        acc.add(daily_frames("2024-02-01", 29, lambda i: 2.0))
        self.assertTrue(bool(acc.result()["complete"][0]))

    def test_empty_accumulator_raises(self):
        with self.assertRaises(ValueError):
            MonthlyMeans().result()


if __name__ == "__main__":
    unittest.main()
