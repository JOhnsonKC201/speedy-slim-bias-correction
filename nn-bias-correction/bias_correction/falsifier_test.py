import numpy as np
import pandas as pd
import pytest
import xarray as xr

from bias_correction import falsifier as fz


def _ds(offset: float, rain: float | None = None) -> xr.Dataset:
    time = pd.date_range("1979-01-01", "2014-12-01", freq="MS")
    lat, lon = np.array([-45.0, 0.0, 45.0]), np.array([0.0, 120.0, 240.0])
    shape = (time.size, lat.size, lon.size)
    data = {v: (("time", "lat", "lon"), np.full(shape, 280.0 + offset))
            for v in ("tas", "ta500", "hus700")}
    data["pr"] = (("time", "lat", "lon"), np.full(shape, 3.0 / 86400.0))
    if rain is not None:
        data["term_rain"] = (("time", "lat", "lon"), np.full(shape, rain / 86400.0))
    return xr.Dataset(data, coords={"time": time, "lat": lat, "lon": lon})


def test_uniform_bias_gives_its_magnitude_for_every_metric():
    m = fz.headline_metrics(_ds(1.5), _ds(0.0))
    assert set(m) == {name for name, _, _ in fz.HEADLINE}
    assert all(v == pytest.approx(1.5) for v in m.values())


def test_seasonal_metric_sees_only_its_months():
    run, era = _ds(0.0), _ds(0.0)
    jja = run.time.dt.month.isin([6, 7, 8])
    run["tas"] = run["tas"].where(~jja, run["tas"] + 2.0)
    m = fz.headline_metrics(run, era)
    assert m["tas_JJA"] == pytest.approx(2.0)
    assert m["tas_DJF"] == pytest.approx(0.0)
    assert 0.0 < m["tas_annual"] < 2.0


def test_total_precip_adds_term_rain():
    assert fz.total_precip(_ds(0.0)) == pytest.approx(3.0)
    assert fz.total_precip(_ds(0.0, rain=0.5)) == pytest.approx(3.5)


def test_a_gain_inside_the_seed_spread_is_not_a_win():
    plain = {"a": 2.0, "b": 2.0}
    wins = fz.wins_over_plain(plain, {"a": 1.0, "b": 1.9}, {"a": 1.2, "b": 1.5})
    assert wins["a"]["beats_s0"] and wins["a"]["beats_s7"]   # spread 0.2
    assert not wins["b"]["beats_s0"]                          # gain 0.1 < 0.4


def test_each_clause_fires_on_its_own():
    win = {"beats_s0": True, "beats_s7": True}
    three = {str(i): win for i in range(3)}
    ok = fz.verdict(2.8, {0: 2.7, 7: 2.6}, {0: 0.01, 7: 0.02}, three)
    assert not ok["falsified"] and ok["wins_both_seeds"] == 3
    assert fz.verdict(2.8, {0: 2.7, 7: 2.4}, {0: 0.0, 7: 0.0},
                      three)["clauses"]["1_precip_below_90pct"]
    assert fz.verdict(2.8, {0: 2.8, 7: 2.8}, {0: 0.0, 7: 0.06},
                      three)["clauses"]["2_cap_above_limit"]
    half = {**three, "2": {"beats_s0": True, "beats_s7": False}}
    assert fz.verdict(2.8, {0: 2.8, 7: 2.8}, {0: 0.0, 7: 0.0},
                      half)["clauses"]["3_fewer_than_3_wins"]
