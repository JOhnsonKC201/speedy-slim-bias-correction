"""Tests for the per-year ERA5 cache (no model run, no cloud access).

The expensive half of `build_year` is a full nudged model year, which is a
server job rather than a unit test. What is tested here is the part that can
silently corrupt a multi-hour build: completion marking, resumability, and
the refusal to mix products built with different settings.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bias_correction.era5_cache import (
    CACHE_VERSION,
    CLIM_FORCING_LABEL,
    DAYS_PER_CACHED_YEAR,
    DEFAULT_LAND_MODEL,
    LEGACY_LAND_MODEL,
    STATE_FIELDS,
    _era5_path,
    _manifest_path,
    _save_atomic,
    _states_path,
    cache_meta,
    forcing_label,
    is_cached,
    load_year,
    nudging_target,
    reuse_era5_targets,
    state_slot_indices,
    states_for_cache,
)
from bias_correction.era5_data import (
    check_year_is_complete,
    times_to_seconds,
)
from bias_correction.nn_bias_correction import TERM_Q_PER_STATE_Q
from jcm.physics_interface import PhysicsState
from jcm.physics.speedy.speedy_coords import get_speedy_coords

NT, NLEV, NLON, NLAT = 4, 8, 64, 32
VARS_3D = ("u_wind", "v_wind", "temperature", "specific_humidity")


def _real_clock(year, n, cadence_hours):
    """True timestamps of ``n`` slots from 00 UTC 1 January, seconds since 1970."""
    return times_to_seconds(pd.date_range(f"{year}-01-01", periods=n,
                                          freq=f"{cadence_hours}h").values)


def _fake_cached_year(root, year, meta, *, write_manifest=True):
    """Lay down a year the way `build_year` does, without running a model."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    shape = (NT, NLEV, NLON, NLAT)
    fields = {v: np.full(shape, float(i), dtype=np.float32)
              for i, v in enumerate(VARS_3D)}
    # A realistic clock: seconds since 1970 for a 2001 start, ~9.8e8. Using a
    # small arange here would hide the precision requirement the cache relies
    # on (see test_clock_survives_the_round_trip_exactly).
    seconds = _real_clock(year, NT, 6)
    _save_atomic(_era5_path(root, year), time_seconds=seconds,
                 **{f"era5__{k}": v for k, v in fields.items()})
    _save_atomic(_states_path(root, year),
                 **{f"state__{n}": np.full(shape, 1.0, dtype=np.float32)
                    for n in STATE_FIELDS})
    if write_manifest:
        _manifest_path(root, year).write_text(json.dumps(meta, indent=2))
    return fields, seconds


class TestCacheMeta(unittest.TestCase):
    def setUp(self):
        self.coords = get_speedy_coords(layers=8, spectral_truncation=21)

    def test_records_the_grid_and_the_run_settings(self):
        meta = cache_meta(self.coords, cadence_hours=6, save_days=1.25,
                          tau_seconds=21600.0, time_step_minutes=30.0,
                          spinup_days=10.0)
        self.assertEqual(meta["cache_version"], CACHE_VERSION)
        self.assertEqual(meta["layers"], 8)
        self.assertEqual((meta["nlon"], meta["nlat"]),
                         tuple(int(x) for x in self.coords.horizontal.nodal_shape))
        self.assertEqual(meta["cadence_hours"], 6)

    def test_a_different_grid_produces_different_metadata(self):
        # The guard that stops a T31 product being read by a T63 run, which
        # previously surfaced as all-NaN scores rather than an error.
        t31 = cache_meta(get_speedy_coords(layers=8, spectral_truncation=31),
                         cadence_hours=6, save_days=1.25, tau_seconds=21600.0,
                         time_step_minutes=30.0, spinup_days=10.0)
        t21 = cache_meta(self.coords, cadence_hours=6, save_days=1.25,
                         tau_seconds=21600.0, time_step_minutes=30.0,
                         spinup_days=10.0)
        self.assertNotEqual(t31, t21)


class TestForcingRecorded(unittest.TestCase):
    """A cache nudged under one SST field is never read as another."""

    def setUp(self):
        self.coords = get_speedy_coords(layers=8, spectral_truncation=21)

    def _meta(self, forcing):
        return cache_meta(self.coords, cadence_hours=6, save_days=1.25,
                          tau_seconds=21600.0, time_step_minutes=30.0,
                          spinup_days=10.0, forcing=forcing)

    def test_default_is_the_climatology(self):
        self.assertEqual(forcing_label(None), CLIM_FORCING_LABEL)
        default = cache_meta(self.coords, cadence_hours=6, save_days=1.25,
                             tau_seconds=21600.0, time_step_minutes=30.0,
                             spinup_days=10.0)
        self.assertEqual(default["forcing"], CLIM_FORCING_LABEL)

    def test_observed_sst_cache_differs_from_the_climatology_one(self):
        label = forcing_label("/root/jcm/data/forcing_aimip_t31_7810_2501.nc")
        self.assertEqual(label, "forcing_aimip_t31_7810_2501.nc")
        self.assertNotEqual(self._meta(label), self._meta(CLIM_FORCING_LABEL))


class TestModelUnits(unittest.TestCase):
    """Where a v3 model state (q in kg/kg) meets the g/kg cache."""

    def test_nudging_target_humidity_is_kg_per_kg(self):
        # ERA5 fields in the cache are g/kg; a NudgingTarget is in model
        # units. Passing g/kg through relaxes the model toward 1000x the
        # real humidity, which is the units bug in its v3 form.
        seconds = _real_clock(2004, 3, 6)
        shape = (3, NLEV, 4, 3)
        fields = {v: np.full(shape, 5.0, dtype=np.float32) for v in VARS_3D}
        target = nudging_target(fields, seconds)
        np.testing.assert_allclose(
            np.asarray(target.specific_humidity.values), 5.0 / TERM_Q_PER_STATE_Q)
        np.testing.assert_allclose(np.asarray(target.temperature.values), 5.0)

    def test_nudging_target_carries_the_true_dates(self):
        seconds = _real_clock(2004, 3, 6)
        shape = (3, NLEV, 4, 3)
        fields = {v: np.zeros(shape, dtype=np.float32) for v in VARS_3D}
        times = nudging_target(fields, seconds).temperature.times
        back = np.asarray(times.to_datetime64()).astype("datetime64[s]")
        np.testing.assert_array_equal(
            back, pd.date_range("2004-01-01", periods=3,
                                freq="6h").values.astype("datetime64[s]"))

    def test_states_are_stored_in_g_per_kg(self):
        shape = (2, NLEV, 4, 3)
        ps = PhysicsState(**{n: np.full(shape, 1.0, dtype=np.float32)
                             for n in STATE_FIELDS},
                          tracers={})
        ps = ps.copy(specific_humidity=np.full(shape, 4e-3, dtype=np.float32))
        stored = states_for_cache(ps)
        np.testing.assert_allclose(stored["state__specific_humidity"], 4.0,
                                   rtol=1e-6)
        np.testing.assert_allclose(stored["state__temperature"], 1.0)
        self.assertEqual(stored["state__temperature"].dtype, np.float32)


class TestCompletionAndResume(unittest.TestCase):
    """A multi-hour build must be safe to interrupt and restart."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.meta = cache_meta(
            get_speedy_coords(layers=8, spectral_truncation=21),
            cadence_hours=6, save_days=1.25, tau_seconds=21600.0,
            time_step_minutes=30.0, spinup_days=10.0)

    def tearDown(self):
        self._tmp.cleanup()

    def test_complete_year_is_reported_cached(self):
        _fake_cached_year(self.root, 2001, self.meta)
        self.assertTrue(is_cached(self.root, 2001))
        self.assertTrue(is_cached(self.root, 2001, self.meta))

    def test_missing_year_is_not_cached(self):
        self.assertFalse(is_cached(self.root, 1999))

    def test_arrays_without_a_manifest_are_not_cached(self):
        # The interrupted-build case: the heavy files landed but the run died
        # before finishing. Treating that as done would train on a truncated
        # year, so the manifest is written last and is the only marker.
        _fake_cached_year(self.root, 2001, self.meta, write_manifest=False)
        self.assertTrue(_era5_path(self.root, 2001).exists())
        self.assertFalse(is_cached(self.root, 2001))

    def test_settings_change_invalidates_the_year(self):
        _fake_cached_year(self.root, 2001, self.meta)
        other = dict(self.meta, tau_seconds=43200.0)
        self.assertFalse(is_cached(self.root, 2001, other))

    def test_atomic_write_leaves_no_temporary_behind(self):
        _fake_cached_year(self.root, 2001, self.meta)
        self.assertEqual(list(self.root.glob("*.tmp.npz")), [])


class TestLandModelRecorded(unittest.TestCase):
    """The nudged run's land model is part of what a cached year means.

    jax-gcm 3.1 made SPEEDY's slab land the default; every cache built before
    that ran prescribed land and its manifest says nothing about it. A slab
    retrain must not silently learn from prescribed-land nudges.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.coords = get_speedy_coords(layers=8, spectral_truncation=21)

    def tearDown(self):
        self._tmp.cleanup()

    def _meta(self, **kw):
        return cache_meta(self.coords, cadence_hours=6, save_days=1.25,
                          tau_seconds=21600.0, time_step_minutes=30.0,
                          spinup_days=10.0, **kw)

    def test_default_is_jax_gcm_31s_slab_land(self):
        self.assertEqual(DEFAULT_LAND_MODEL, "slab")
        self.assertEqual(self._meta()["land_model"], "slab")
        self.assertNotEqual(self._meta(land_model="prescribed"), self._meta())

    def test_an_old_manifest_reads_as_prescribed_land(self):
        legacy = {k: v for k, v in self._meta().items() if k != "land_model"}
        _fake_cached_year(self.root, 2001, legacy)
        self.assertEqual(LEGACY_LAND_MODEL, "prescribed")
        self.assertTrue(is_cached(self.root, 2001, self._meta(land_model="prescribed")))
        self.assertFalse(is_cached(self.root, 2001, self._meta()))
        load_year(self.root, 2001, meta=self._meta(land_model="prescribed"))
        with self.assertRaisesRegex(ValueError, "land_model"):
            load_year(self.root, 2001, meta=self._meta())

    def test_unknown_land_model_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "land_model"):
            self._meta(land_model="bucket")

    def test_a_slab_cache_is_never_read_as_slim(self):
        _fake_cached_year(self.root, 2001, self._meta())
        self.assertFalse(is_cached(self.root, 2001, self._meta(land_model="slim")))
        with self.assertRaisesRegex(ValueError, "land_model"):
            load_year(self.root, 2001, meta=self._meta(land_model="slim"))

    def test_land_args_pair_slim_with_its_file(self):
        import argparse
        from bias_correction.era5_cache import add_land_args, check_land_args
        ap = argparse.ArgumentParser()
        add_land_args(ap)
        self.assertEqual(ap.parse_args([]).land_model, DEFAULT_LAND_MODEL)
        check_land_args(ap.parse_args(["--land-model", "slim", "--slim-file", "x.nc"]))
        check_land_args(ap.parse_args([]))
        for argv in (["--land-model", "slim"], ["--slim-file", "x.nc"]):
            with self.assertRaises(SystemExit):
                check_land_args(ap.parse_args(argv))

    def test_attach_slim_reads_the_properties_onto_the_forcing(self):
        import xarray as xr
        from jcm.forcing import ForcingData
        from jcm.forcing_assembly import _model_latlon_deg
        from jcm.physics.surface.slim.properties import MONTHLY_FIELDS
        from bias_correction.era5_cache import attach_slim
        lat, lon = (np.asarray(x) for x in _model_latlon_deg(self.coords))
        times = np.array([np.datetime64(f"2000-{m:02d}-01") for m in range(1, 13)])
        data = {k: (("time", "lat", "lon"), np.ones((12, lat.size, lon.size), np.float32))
                for k in MONTHLY_FIELDS}
        data["glc_mask"] = (("lat", "lon"), np.zeros((lat.size, lon.size), np.float32))
        path = str(Path(self._tmp.name) / "slim.nc")
        xr.Dataset(data, coords={"time": times, "lat": lat, "lon": lon}).to_netcdf(path)
        forcing = ForcingData.zeros(self.coords.horizontal.nodal_shape)
        self.assertIs(attach_slim(forcing, self.coords, None), forcing)
        props = attach_slim(forcing, self.coords, path).slim_properties
        self.assertEqual(set(props), set(MONTHLY_FIELDS) | {"glc_mask"})


class TestReuseEra5Targets(unittest.TestCase):
    """Rebuilding the nudged runs (new land model) reuses the ERA5 on disk.

    The ERA5 targets depend on the grid, the cadence and the stored units, not
    on the model the nudged run used, so a slab-land rebuild need not stream
    twenty years of reanalysis again.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.src = Path(self._tmp.name) / "old"
        coords = get_speedy_coords(layers=8, spectral_truncation=21)
        kw = dict(cadence_hours=6, save_days=1.25, tau_seconds=21600.0,
                  time_step_minutes=30.0, spinup_days=10.0)
        self.old_meta = {k: v for k, v in cache_meta(coords, **kw).items()
                         if k != "land_model"}            # a legacy manifest
        self.new_meta = cache_meta(coords, **kw)          # slab
        self.fields, self.seconds = _fake_cached_year(self.src, 2001, self.old_meta)
        self.coords = coords
        self.kw = kw

    def tearDown(self):
        self._tmp.cleanup()

    def test_returns_the_stored_targets(self):
        fields, seconds = reuse_era5_targets(self.src, 2001, self.new_meta)
        np.testing.assert_array_equal(seconds, self.seconds)
        self.assertEqual(sorted(fields), sorted(self.fields))
        for k, v in self.fields.items():
            np.testing.assert_array_equal(fields[k], v)

    def test_refuses_a_different_grid_or_cadence(self):
        for change in ({"nlon": 999}, {"cadence_hours": 3}, {"cache_version": 2}):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, list(change)[0]):
                    reuse_era5_targets(self.src, 2001, dict(self.new_meta, **change))

    def test_settings_that_only_touch_the_model_do_not_matter(self):
        other = dict(self.new_meta, tau_seconds=43200.0, forcing="x.nc",
                     land_model="prescribed")
        reuse_era5_targets(self.src, 2001, other)

    def test_missing_year_raises(self):
        with self.assertRaises(FileNotFoundError):
            reuse_era5_targets(self.src, 1999, self.new_meta)


class TestShortYearGuard(unittest.TestCase):
    """A source year that stops early must fail loudly, not cache quietly."""

    def test_a_full_year_passes(self):
        # 6-hourly over 365 model days is 1460 slots.
        check_year_is_complete(1460, DAYS_PER_CACHED_YEAR, 6, 2001)
        check_year_is_complete(365, DAYS_PER_CACHED_YEAR, 24, 2001)   # daily

    def test_the_real_2023_stub_raises(self):
        # The case that actually occurred: the WeatherBench2 store ends
        # 2023-01-10, so a full-year request returns 40 six-hourly slots. It
        # was cached as a complete year before this guard existed, with 355 of
        # its days nudged toward one frozen January snapshot.
        with self.assertRaises(ValueError) as cm:
            check_year_is_complete(40, DAYS_PER_CACHED_YEAR, 6, 2023)
        msg = str(cm.exception)
        self.assertIn("40", msg)
        self.assertIn("1460", msg)
        self.assertIn("2023", msg)

    def test_a_partial_request_of_a_full_year_is_fine(self):
        # Asking for fewer days than a year is legitimate; the guard compares
        # against what was REQUESTED, not against a whole year.
        check_year_is_complete(20, 5, 6, 2001)
        with self.assertRaises(ValueError):
            check_year_is_complete(12, 5, 6, 2001)

    def test_a_short_year_cannot_pair_enough_frames_to_train(self):
        # Belt and braces: even if a short year reached disk, the pairing
        # yields only a handful of frames, all inside spin-up. state_slot_
        # indices caps at the available slots rather than clamping.
        idx = state_slot_indices(292, 1.25, 6, 40)
        self.assertEqual(len(idx), 7)
        self.assertTrue((idx < 40).all())


class TestStateSlotPairing(unittest.TestCase):
    """The frame-to-target pairing, i.e. where the label lag came from."""

    def test_frame_zero_is_one_save_in_not_zero(self):
        # The first save lands at t = save_interval. Pairing frame 0 with slot
        # 0 would lag every label by one save interval.
        idx = state_slot_indices(292, 1.25, 6, 1460)
        self.assertEqual(idx[0], 5)

    def test_unpaired_tail_frames_are_dropped_not_clipped(self):
        # A 292-frame year needs slots 5..1460, but only 0..1459 exist. The
        # last frame must be dropped; clipping would pair it with a stale
        # target and look perfectly healthy.
        idx = state_slot_indices(292, 1.25, 6, 1460)
        self.assertEqual(len(idx), 291)
        self.assertEqual(idx[-1], 1455)
        self.assertTrue((idx < 1460).all())

    def test_spacing_is_one_save_interval(self):
        idx = state_slot_indices(292, 1.25, 6, 1460)
        np.testing.assert_array_equal(np.diff(idx), 5)

    def test_daily_saves_pair_one_slot_per_day(self):
        # The offline configuration: daily saves against a daily-sampled target.
        idx = state_slot_indices(10, 1.0, 24, 10)
        np.testing.assert_array_equal(idx, np.arange(1, 10))

    def test_rejects_a_cadence_that_cannot_pair(self):
        # 1.25 d saves against 24 h ERA5 is 1.25 slots per save: no integer
        # pairing exists, so refuse rather than round into a drifting offset.
        with self.assertRaises(ValueError):
            state_slot_indices(10, 1.25, 24, 100)


class TestLoadYear(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.meta = cache_meta(
            get_speedy_coords(layers=8, spectral_truncation=21),
            cadence_hours=6, save_days=1.25, tau_seconds=21600.0,
            time_step_minutes=30.0, spinup_days=10.0)
        self.fields, self.seconds = _fake_cached_year(self.root, 2001,
                                                      self.meta)

    def tearDown(self):
        self._tmp.cleanup()

    def test_round_trips_fields_and_clock(self):
        fields, seconds, states = load_year(self.root, 2001, meta=self.meta)
        np.testing.assert_array_equal(seconds, self.seconds)
        for name in VARS_3D:
            np.testing.assert_array_equal(fields[name], self.fields[name])
        self.assertEqual(set(states), set(STATE_FIELDS))

    def test_clock_survives_the_round_trip_exactly(self):
        # Fields are stored as float32 to halve the cache, but the clock must
        # not be: seconds since 1970 are ~1e9, where float32 resolves only to
        # ~64 s, which is enough to send a BY_DATE lookup to the wrong 6-hourly
        # slot. Exact equality is the guard against a future blanket cast.
        _, seconds, _ = load_year(self.root, 2001)
        self.assertEqual(seconds.dtype, np.float64)
        np.testing.assert_array_equal(seconds, self.seconds)
        self.assertNotEqual(float(np.float32(self.seconds[1])),
                            self.seconds[1],
                            "test clock is too small to exercise the precision "
                            "requirement it exists to document")

    def test_can_skip_the_states(self):
        # The offline stage wants only the targets; skipping the states avoids
        # reading a few hundred MB per year it will not use.
        _, _, states = load_year(self.root, 2001, with_states=False)
        self.assertIsNone(states)

    def test_rejects_a_year_built_with_other_settings(self):
        wrong = dict(self.meta, cadence_hours=24)
        with self.assertRaises(ValueError) as cm:
            load_year(self.root, 2001, meta=wrong)
        self.assertIn("cadence_hours", str(cm.exception))

    def test_missing_manifest_raises_rather_than_returning_partial_data(self):
        _manifest_path(self.root, 2001).unlink()
        with self.assertRaises(FileNotFoundError):
            load_year(self.root, 2001)


if __name__ == "__main__":
    unittest.main()
