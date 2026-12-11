"""Tests for the area-mean water budget of AIMIP monthly output."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from bias_correction.water_budget import KG_M2_S_TO_MM_DAY, water_budget


def _run(pr_mm_day, ev_mm_day, months=24):
    """A monthly dataset on a 4 x 3 grid, fields constant in time."""
    lat = np.array([-60.0, 0.0, 60.0])
    lon = np.array([0.0, 90.0, 180.0, 270.0])
    time = pd.date_range("1979-01-01", periods=months, freq="MS")
    shape = (months, lat.size, lon.size)

    def field(v):
        return (("time", "lat", "lon"),
                np.broadcast_to(np.asarray(v, float) / KG_M2_S_TO_MM_DAY, shape).copy())

    return xr.Dataset({"pr": field(pr_mm_day), "evspsbl": field(ev_mm_day)},
                      coords={"time": time, "lat": lat, "lon": lon})


def test_uniform_fields_give_their_value_in_mm_per_day():
    out = water_budget(_run(3.0, 2.5), {"global": None},
                       {"1979-1980": ("1979-01", "1980-12")})
    row = out.iloc[0]
    assert row["period"] == "1979-1980" and row["region"] == "global"
    assert row["P"] == pytest.approx(3.0)
    assert row["E"] == pytest.approx(2.5)
    assert row["P_minus_E"] == pytest.approx(0.5)


def test_area_weighting_is_cos_latitude():
    # Rain only at the equator row: the cos-lat global mean is 1/(1+2*cos60).
    pr = np.zeros((3, 4))
    pr[1, :] = 4.0
    out = water_budget(_run(pr, 0.0), {"global": None},
                       {"all": ("1979-01", "1980-12")})
    w = np.cos(np.deg2rad([-60.0, 0.0, 60.0]))
    assert out.iloc[0]["P"] == pytest.approx(4.0 * w[1] / w.sum())


def test_masks_select_regions_and_periods_select_time():
    ds = _run(1.0, 1.0)
    ds["pr"][12:] = 5.0 / KG_M2_S_TO_MM_DAY          # second year wetter
    land = xr.DataArray(np.array([[True, False, False, False]] * 3),
                        dims=("lat", "lon"), coords={"lat": ds.lat, "lon": ds.lon})
    ds["evspsbl"] = ds["evspsbl"].where(~land, 2.0 / KG_M2_S_TO_MM_DAY)
    out = water_budget(ds, {"land": land, "ocean": ~land},
                       {"1979": ("1979-01", "1979-12"), "1980": ("1980-01", "1980-12")})
    get = out.set_index(["period", "region"])
    assert get.loc[("1979", "land"), "E"] == pytest.approx(2.0)
    assert get.loc[("1979", "ocean"), "E"] == pytest.approx(1.0)
    assert get.loc[("1980", "ocean"), "P"] == pytest.approx(5.0)
    assert len(out) == 4


def test_missing_evaporation_is_a_clear_error():
    ds = _run(1.0, 1.0).drop_vars("evspsbl")
    with pytest.raises(KeyError, match="evspsbl"):
        water_budget(ds, {"global": None}, {"all": ("1979-01", "1980-12")})


def test_term_and_cap_sources_are_reported_when_the_run_has_them():
    # run_aimip.py writes term_water_flux (the term's own, unconstrained
    # column source) and cap_water_flux (jax-gcm's positivity add-back).
    ds = _run(2.9, 3.1)
    ds["term_water_flux"] = ds["pr"] * 0.0 - 5.78 / KG_M2_S_TO_MM_DAY
    ds["cap_water_flux"] = ds["pr"] * 0.0 + 0.033 / KG_M2_S_TO_MM_DAY
    row = water_budget(ds, {"global": None}, {"all": ("1979", "1980")}).iloc[0]
    assert row["term_source"] == pytest.approx(-5.78)
    assert row["cap_source"] == pytest.approx(0.033)


def test_runs_without_them_get_nan_so_tables_line_up():
    row = water_budget(_run(2.77, 2.77), {"global": None},
                       {"all": ("1979", "1980")}).iloc[0]
    assert np.isnan(row["term_source"]) and np.isnan(row["cap_source"])


def test_the_terms_own_rain_counts_as_precipitation():
    ds = _run(2.0, 3.0)
    ds["term_rain"] = ds["pr"] * 0.0 + 1.0 / KG_M2_S_TO_MM_DAY
    row = water_budget(ds, {"global": None}, {"all": ("1979", "1980")}).iloc[0]
    assert row["P"] == pytest.approx(2.0)          # SPEEDY's own, unchanged
    assert row["term_rain"] == pytest.approx(1.0)
    assert row["P_minus_E"] == pytest.approx(0.0)  # 2 + 1 - 3
