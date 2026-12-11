"""The date bookkeeping that ties cached frames to real SPEEDY runs.

The unit tests pin the pieces with fake dycores. These two run the real model
(T31 SPEEDY on the packaged climatology) to pin the glue between them:

* a nudged-style run started at 00 UTC on 1 January saves frame ``f`` exactly
  at ``multiyear.start_time(year, f, save_days)``, the date every cached frame
  and every ERA5 label is matched by;
* a :class:`RolloutStart` date reaches the forcing and the insolation, not
  just the clock: the same state run from January and from July diverges.
"""
import unittest
from importlib import resources

import jax_datetime as jdt
import numpy as np

from jcm.forcing import ForcingData
from jcm.model import Model
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics
from jcm.terrain import TerrainData

from bias_correction.multiyear import start_time
from bias_correction.online_training import RolloutStart, _run_from_start

SAVE_DAYS = 1.25
DT_MINUTES = 30.0


def _as_datetime64(t: jdt.Datetime) -> np.datetime64:
    return (np.datetime64("1970-01-01T00:00:00", "s")
            + np.timedelta64(int(t.delta.days), "D")
            + np.timedelta64(int(t.delta.seconds), "s"))


def _speedy(start: str) -> Model:
    coords = get_speedy_coords(layers=8, spectral_truncation=31)
    bc = resources.files("jcm.data.bc.t30.clim")
    terrain = TerrainData.from_file(bc / "terrain.nc", coords=coords)
    return Model(coords=coords, terrain=terrain, physics=speedy_physics(),
                 start_time=start, time_step=DT_MINUTES)


def _forcing(model: Model) -> ForcingData:
    bc = resources.files("jcm.data.bc.t30.clim")
    return ForcingData.from_file(bc / "forcing.nc", coords=model.coords)


class TestCachedFrameDates(unittest.TestCase):

    def test_saved_frames_sit_at_start_time(self):
        # 2004 is a leap year; the first frames are in January either way,
        # and the arithmetic is the same one the cache uses for every frame.
        model = _speedy("2004-01-01")
        ds = model.run(forcing=_forcing(model), save_interval=SAVE_DAYS,
                       total_time=2 * SAVE_DAYS).to_xarray()
        saved = np.asarray(ds.time.values).astype("datetime64[s]")
        expect = np.array([_as_datetime64(start_time(2004, f, SAVE_DAYS))
                           for f in range(2)])
        np.testing.assert_array_equal(saved, expect)


class TestRolloutStartReachesForcing(unittest.TestCase):

    def test_january_and_july_starts_diverge(self):
        model = _speedy("2001-01-01")
        forcing = _forcing(model)
        model.run(forcing=forcing, save_interval=1.0, total_time=1.0)
        state = model.run_state.dynamics
        span = 6 * DT_MINUTES / (24 * 60)          # six steps, whole seconds
        ends = []
        for when in ("2001-01-15T00:00", "2001-07-15T00:00"):
            start = RolloutStart(state, jdt.to_datetime(when))
            final, _ = _run_from_start(model, start, forcing,
                                       save_interval=span, total_time=span)
            ends.append(np.asarray(
                model.dycore.to_physics_state(final.dynamics).temperature))
        # Identical states and physics: only the date differs, so any
        # difference comes from the forcing and insolation seeing it.
        self.assertGreater(float(np.abs(ends[0] - ends[1]).max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
