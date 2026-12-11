"""AIMIP-style diagnostics for tools/run_aimip.py output, against ERA5.

Covers the AIMIP evaluation themes that a T31 SPEEDY run can speak to:

  E1  time-mean biases over the training period 1979-2014     bias_maps.png
  E2  trends and the 1979-2024 record, global / land / ocean   timeseries.png
  E3  ENSO: precipitation correlation with Nino 3.4           enso.png
  E5  response to uniform +2 K / +4 K SST                     sst_response.png

and writes every number behind them to CSV: metrics.csv (bias and RMSE by
period), trends.csv, sst_response.csv, and water_budget.csv (global, land and
ocean P, E and P - E for every run; a term that deletes water shows P < E). The ERA5 reference is the monthly file
from tools/era5_monthly_reference.py (64x32, 1979-2022), interpolated onto
the model's T31 Gaussian grid. Areas are cos(latitude) weighted; land is a
land fraction above one half on each grid.

Runs are given as TAG=PATH. Tags ``p2k`` and ``p4k`` are the warm-SST runs and
are compared with the tag given by ``--control``. Usage (any cwd):

    python tools/aimip_diagnostics.py --era5 /root/jcm/era5_monthly/era5_monthly_64x32_1979-2022.nc \\
        --forcing /root/jcm/data/forcing_aimip_t31_7810_2501.nc \\
        --run plain=/root/jcm/aimip_out/aimip_plain_r1.nc \\
        --run p2k=/root/jcm/aimip_out/aimip_plain_p2k.nc \\
        --run p4k=/root/jcm/aimip_out/aimip_plain_p4k.nc \\
        --out-dir /root/jcm/aimip_diag
"""
from __future__ import annotations

import argparse
import os
from importlib import resources

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bias_correction.water_budget import water_budget  # noqa: E402

TRAIN = ("1979-01", "2014-12")
TEST = ("2015-01", "2022-12")          # ERA5 reference ends with 2022
WARM = ("p2k", "p4k")
VARS = {"tas": ("near-surface T", "K", 1.0),
        "ta850": ("T 850 hPa", "K", 1.0),
        "ta500": ("T 500 hPa", "K", 1.0),
        "hus700": ("q 700 hPa", "g/kg", 1.0),
        "pr": ("precipitation", "mm/day", 86400.0)}
INK, SECONDARY, MUTED, GRID, PAPER = ("#0b0b0b", "#52514e", "#898781",
                                      "#e1e0d9", "#fcfcfb")
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")   # the project's validated slots


def style(ax, title=None):
    ax.set_facecolor(PAPER)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=SECONDARY, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    if title:
        ax.set_title(title, color=INK, loc="left", fontsize=11)


def load_run(path: str) -> xr.Dataset:
    ds = xr.open_dataset(path)
    ds = ds.sel(time=ds["complete"].values.astype(bool))
    ds = ds.sel(time=slice("1979-01", None))
    return ds.transpose("time", "lat", "lon")


def on_common_grid(runs: dict, tol: float = 1e-6) -> dict:
    """Give every run the first run's lat and lon.

    Runs written by different code paths can differ in the last bits of the
    Gaussian latitudes (7e-15 degrees between the slab and SLIM runs), and
    xarray then joins on the exact values and silently drops those rows when
    two runs are subtracted. A real grid difference beyond ``tol`` is refused.
    """
    first = next(iter(runs.values()))
    out = {}
    for tag, ds in runs.items():
        for dim in ("lat", "lon"):
            if ds.sizes[dim] != first.sizes[dim] or \
                    float(np.abs(ds[dim].values - first[dim].values).max()) > tol:
                raise ValueError(f"run {tag!r} is on a different {dim} grid")
        out[tag] = ds.assign_coords(lat=first.lat.values, lon=first.lon.values)
    return out


def era5_on_model_grid(path: str, lat, lon) -> xr.Dataset:
    era = xr.open_dataset(path).rename(latitude="lat", longitude="lon")
    era = era.transpose("time", "lat", "lon")
    wrap = era.isel(lon=0).assign_coords(lon=era.lon.values[0] + 360.0)
    era = xr.concat([era, wrap], dim="lon")
    return era.interp(lat=lat, lon=lon, kwargs={"fill_value": None})


def land_masks(lat, lon):
    terr = xr.open_dataset(resources.files("jcm.data.bc.t30.clim") / "terrain.nc")
    lsm = terr["lsm"].transpose("lat", "lon").interp(lat=lat, lon=lon,
                                                     method="nearest")
    land = lsm > 0.5
    return land, ~land


def area_mean(da, mask=None):
    w = np.cos(np.deg2rad(da.lat)) * xr.ones_like(da.isel(time=0, drop=True)
                                                  if "time" in da.dims else da)
    if mask is not None:
        w = w.where(mask, 0.0)
    return da.weighted(w.fillna(0.0)).mean(("lat", "lon"))


def anomalies(series: xr.DataArray) -> xr.DataArray:
    clim = series.sel(time=slice(*TRAIN)).groupby("time.month").mean()
    return series.groupby("time.month") - clim


def trend_per_decade(series: xr.DataArray, span=TRAIN) -> float:
    s = series.sel(time=slice(*span))
    years = (s.time.dt.year + (s.time.dt.month - 0.5) / 12.0).values
    return float(np.polyfit(years, s.values, 1)[0] * 10.0)


# --------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------

def bias_metrics(runs, era) -> pd.DataFrame:
    """Global time-mean bias and RMSE of the time-mean field, by period."""
    rows = []
    for tag, ds in runs.items():
        if tag in WARM:
            continue
        for period, span in (("1979-2014 train", TRAIN), ("2015-2022 test", TEST)):
            for var, (_, unit, scale) in VARS.items():
                diff = ((ds[var].sel(time=slice(*span)).mean("time")
                         - era[var].sel(time=slice(*span)).mean("time")) * scale)
                w = np.cos(np.deg2rad(diff.lat)) * xr.ones_like(diff)
                rows.append({
                    "run": tag, "period": period, "variable": var, "units": unit,
                    "bias": float(diff.weighted(w).mean()),
                    "rmse": float(np.sqrt((diff ** 2).weighted(w).mean()))})
    return pd.DataFrame(rows)


def tas_series(runs, era, land, ocean):
    out = {"ERA5": {r: area_mean(era["tas"], m) for r, m in
                    (("global", None), ("land", land), ("ocean", ocean))}}
    for tag, ds in runs.items():
        if tag in WARM:
            continue
        out[tag] = {r: area_mean(ds["tas"], m) for r, m in
                    (("global", None), ("land", land), ("ocean", ocean))}
    return out


def trend_table(series) -> pd.DataFrame:
    rows = []
    for source, regions in series.items():
        for region, s in regions.items():
            rows.append({"source": source, "region": region,
                         "trend_1979_2014_K_per_decade": trend_per_decade(s),
                         "trend_1979_2022_K_per_decade":
                             trend_per_decade(s, ("1979-01", "2022-12"))})
    return pd.DataFrame(rows)


def sst_response(runs, control, land, ocean) -> pd.DataFrame:
    rows = []
    base = runs[control]
    for tag in WARM:
        if tag not in runs:
            continue
        for var in ("tas", "ts", "pr"):
            d = (runs[tag][var] - base[var]).mean("time")
            ref = base[var].mean("time")
            for region, mask in (("global", None), ("land", land), ("ocean", ocean)):
                w = np.cos(np.deg2rad(d.lat)) * xr.ones_like(d)
                if mask is not None:
                    w = w.where(mask, 0.0)
                delta = float(d.weighted(w).mean())
                row = {"run": tag, "variable": var, "region": region,
                       "delta": delta * (86400.0 if var == "pr" else 1.0),
                       "units": "mm/day" if var == "pr" else "K"}
                if var == "pr":
                    row["percent"] = 100.0 * delta / float(ref.weighted(w).mean())
                rows.append(row)
    return pd.DataFrame(rows)


def budget_table(runs, land, ocean) -> pd.DataFrame:
    """P, E, P - E (mm/day) for every run, warm runs included.

    1979-1980 is the window the November 2026 budget check used; 1979-2014 is
    the AIMIP training period. Runs without ``evspsbl`` are skipped by name.
    """
    spans = {"1979-1980": ("1979-01", "1980-12"), "1979-2014 train": TRAIN}
    masks = {"global": None, "land": land, "ocean": ocean}
    frames = []
    for tag, ds in runs.items():
        if "evspsbl" not in ds:
            print(f"water budget: {tag} has no evspsbl, skipped")
            continue
        frames.append(water_budget(ds, masks, spans).assign(run=tag))
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out[["run", "period", "region", "P", "E", "P_minus_E",
                "term_source", "cap_source", "term_rain"]]


def nino34(forcing_path: str) -> xr.DataArray:
    f = xr.open_dataset(forcing_path)
    box = f["sst"].sel(lat=slice(-5, 5), lon=slice(190, 240))
    w = np.cos(np.deg2rad(box.lat)) * xr.ones_like(box.isel(time=0, drop=True))
    idx = box.weighted(w).mean(("lat", "lon"))
    idx = idx.assign_coords(time=idx.time.values.astype("datetime64[M]")
                            .astype("datetime64[ns]"))
    return anomalies(idx.sel(time=slice("1979-01", None)))


def correlation_map(pr: xr.DataArray, index: xr.DataArray) -> xr.DataArray:
    pr_anom = anomalies(pr)
    common = np.intersect1d(pr_anom.time.values, index.time.values)
    a = pr_anom.sel(time=common)
    b = index.sel(time=common)
    return xr.corr(a, b, dim="time")


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

# Same slots as tools/score_forecasts.py: plain blue, shipped term orange, the
# AIMIP-split retrained term green, so a run keeps its colour in every figure.
PINNED = {"plain": 0, "shipped": 1, "term": 2}
NAMES = {"plain": "plain", "shipped": "shipped term", "term": "retrained term"}


def colours(tags):
    free = iter(i for i in range(len(SERIES)) if i not in
                {PINNED[t] for t in tags if t in PINNED})
    return {t: SERIES[PINNED[t] if t in PINNED else next(free)] for t in tags}


def plot_timeseries(series, trends, path):
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    fig.patch.set_facecolor(PAPER)
    col = colours([s for s in series if s != "ERA5"])
    for ax, region in zip(axes, ("global", "land", "ocean")):
        for source, regions in series.items():
            s = anomalies(regions[region]).rolling(time=12, center=True).mean()
            t = trends.query("source == @source and region == @region")
            label = (f"{NAMES.get(source, source)}  ({float(t.trend_1979_2014_K_per_decade.iloc[0]):+.2f}"
                     " K/decade, 1979-2014)")
            ax.plot(s.time.values, s.values, label=label, linewidth=1.6,
                    color=INK if source == "ERA5" else col[source])
        ax.axvspan(np.datetime64("2015-01-01"), np.datetime64("2025-01-01"),
                   color=GRID, alpha=0.5, linewidth=0)
        style(ax, f"{region} near-surface temperature anomaly, 12-month mean (K)")
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    axes[-1].text(np.datetime64("2015-06-01"), axes[-1].get_ylim()[0],
                  " test period", color=MUTED, fontsize=9, va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=PAPER)
    plt.close(fig)


def plot_bias_maps(runs, era, land, path):
    tags = [t for t in runs if t not in WARM]
    names = ("tas", "pr", "ta500", "hus700")
    # Two maps per row, so each panel is wide enough to read on a page.
    fig, axes = plt.subplots(2 * len(tags), 2,
                             figsize=(11, 3.6 * 2 * len(tags) + 0.6),
                             squeeze=False)
    fig.patch.set_facecolor(PAPER)
    limits = {"tas": 8.0, "pr": 4.0, "ta500": 6.0, "hus700": 2.0}
    for r, tag in enumerate(tags):
        for c, var in enumerate(names):
            label, unit, scale = VARS[var]
            diff = ((runs[tag][var].sel(time=slice(*TRAIN)).mean("time")
                     - era[var].sel(time=slice(*TRAIN)).mean("time")) * scale)
            w = np.cos(np.deg2rad(diff.lat)) * xr.ones_like(diff)
            ax = axes[2 * r + c // 2, c % 2]
            mesh = ax.pcolormesh(diff.lon, diff.lat, diff, cmap="RdBu_r",
                                 vmin=-limits[var], vmax=limits[var],
                                 shading="nearest")
            ax.contour(land.lon, land.lat, land.astype(float), levels=[0.5],
                       colors=SECONDARY, linewidths=0.5)
            bias = float(diff.weighted(w).mean())
            rmse = float(np.sqrt((diff ** 2).weighted(w).mean()))
            style(ax, f"{NAMES.get(tag, tag)}: {label}\nbias {bias:+.2f}, RMSE {rmse:.2f} {unit}")
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([-60, 0, 60])
            fig.colorbar(mesh, ax=ax, shrink=0.8, label=unit)
    fig.suptitle("Model minus ERA5, mean over 1979-2014 (AIMIP training period)",
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=PAPER)
    plt.close(fig)


def plot_enso(maps, path):
    fig, axes = plt.subplots(len(maps), 1, figsize=(10, 2.4 * len(maps) + 0.4),
                             squeeze=False)
    fig.patch.set_facecolor(PAPER)
    for ax, (tag, corr) in zip(axes[:, 0], maps.items()):
        band = corr.sel(lat=slice(-30, 30))
        mesh = ax.pcolormesh(band.lon, band.lat, band, cmap="RdBu_r",
                             vmin=-1, vmax=1, shading="nearest")
        style(ax, f"{NAMES.get(tag, tag)}: correlation of monthly precipitation anomaly with Nino 3.4")
        ax.grid(False)
        fig.colorbar(mesh, ax=ax, shrink=0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=PAPER)
    plt.close(fig)


def plot_sst_response(response, runs, control, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor(PAPER)
    tas = response.query("variable == 'tas'")
    regions = ("global", "land", "ocean")
    x = np.arange(len(regions))
    warm = [t for t in WARM if t in runs]
    for i, tag in enumerate(warm):
        vals = [float(tas.query("run == @tag and region == @r").delta.iloc[0])
                for r in regions]
        shift = (i - (len(warm) - 1) / 2) * 0.38      # centred whatever the count
        ax1.bar(x + shift, vals, width=0.36, color=SERIES[i],
                label=f"{tag} minus control")
        dz = (runs[tag]["tas"] - runs[control]["tas"]).mean(("time", "lon"))
        ax2.plot(dz.lat, dz, color=SERIES[i], linewidth=1.8, label=tag)
    ax1.set_xticks(x, regions)
    style(ax1, "Change in near-surface temperature (K)")
    ax1.legend(frameon=False, fontsize=9)
    style(ax2, "Zonal-mean change (K)")
    ax2.set_xlabel("latitude", color=SECONDARY)
    ax2.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=PAPER)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--era5", required=True)
    p.add_argument("--forcing", required=True)
    p.add_argument("--run", action="append", required=True, help="TAG=PATH")
    p.add_argument("--control", default="plain")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    runs = {}
    for item in a.run:
        tag, path = item.split("=", 1)
        runs[tag] = load_run(path)
    runs = on_common_grid(runs)
    first = next(iter(runs.values()))
    lat, lon = first.lat, first.lon
    era = era5_on_model_grid(a.era5, lat, lon)
    land, ocean = land_masks(lat, lon)

    metrics = bias_metrics(runs, era)
    metrics.to_csv(os.path.join(a.out_dir, "metrics.csv"), index=False)
    budget = budget_table(runs, land, ocean)
    budget.to_csv(os.path.join(a.out_dir, "water_budget.csv"), index=False)
    series = tas_series(runs, era, land, ocean)
    trends = trend_table(series)
    trends.to_csv(os.path.join(a.out_dir, "trends.csv"), index=False)
    plot_timeseries(series, trends, os.path.join(a.out_dir, "timeseries.png"))
    plot_bias_maps(runs, era, land, os.path.join(a.out_dir, "bias_maps.png"))

    index = nino34(a.forcing)
    maps = {"ERA5": correlation_map(era["pr"], index)}
    maps.update({t: correlation_map(ds["pr"], index)
                 for t, ds in runs.items() if t not in WARM})
    plot_enso(maps, os.path.join(a.out_dir, "enso.png"))
    nino_box = {t: float(m.sel(lat=slice(-5, 5), lon=slice(190, 240)).mean())
                for t, m in maps.items()}
    pd.Series(nino_box, name="mean_corr_in_nino34_box").to_csv(
        os.path.join(a.out_dir, "enso.csv"))

    if any(t in runs for t in WARM):
        response = sst_response(runs, a.control, land, ocean)
        response.to_csv(os.path.join(a.out_dir, "sst_response.csv"), index=False)
        plot_sst_response(response, runs, a.control,
                          os.path.join(a.out_dir, "sst_response.png"))
    print(metrics.to_string(index=False))
    print(trends.to_string(index=False))
    if not budget.empty:
        print(budget.query("region == 'global'").round(2).to_string(index=False))
    print("ENSO box correlation:", nino_box)
    print("wrote", a.out_dir)


if __name__ == "__main__":
    main()
