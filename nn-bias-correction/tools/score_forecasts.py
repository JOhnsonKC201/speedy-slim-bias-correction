"""Score tools/run_forecasts.py output the WeatherBench 2 way, beside published models.

    python tools/score_forecasts.py              # every wb2_forecasts_<tag>_<year>.nc in WB_OUT_DIR
    WB_CHECK=1 python tools/score_forecasts.py   # also reproduce WB2's own persistence and
                                                 # climatology scores through this pipeline

Truth is WB2's ERA5 on the 64x32 grid run_forecasts.py writes. ACC anomalies are
taken against WB2's 1990-2019 six-hourly ERA5 climatology at each valid time.
The metrics are bias_correction.wb2_scoring. Published scores are WB2's
benchmark_results files for the same grid and year, global region.

WB_CHECK=1 scores persistence (the analysis at the initial time, held for every
lead) and climatology on all of the year's 00 and 12 UTC initialisations and
prints them beside WB2's published numbers. Until those agree, no JCM score from
this script means anything.

A forecast file that is still being written is scored on the initialisations
it has, and the CSV says how many; it is not comparable with the published
scores until it has all of them.

Environment: WB_YEAR (default 2020), WB_OUT_DIR (default <project>/wb2_out),
WB_CHECK (default 0). Writes wb2_scores_<year>.csv and wb2_scores_<year>.png
in WB_OUT_DIR. The first run also caches what it reads from WB2 under
WB_OUT_DIR/reference (ERA5 truth and climatology, about 12 MB per field) and
WB_OUT_DIR/published (the score files); later runs need no network.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

# tools/ sits one level under the project root; see _paths.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _paths import PROJECT_ROOT  # noqa: E402

from bias_correction.wb2_scoring import acc_per_init, mse_per_init  # noqa: E402

YEAR = int(os.environ.get("WB_YEAR", "2020"))
OUT_DIR = os.environ.get("WB_OUT_DIR") or os.path.join(PROJECT_ROOT, "wb2_out")
CHECK = os.environ.get("WB_CHECK", "0") == "1"
ERA5 = ("gs://weatherbench2/datasets/era5/"
        "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr")
CLIMATOLOGY = ("gs://weatherbench2/datasets/era5-hourly-climatology/"
               "1990-2019_6h_64x32_equiangular_conservative.zarr")
RESULTS = "weatherbench2/benchmark_results/{model}_vs_era5_64x32_{year}.nc"
FIELDS = ("geopotential_500", "temperature_850", "specific_humidity_700",
          "u_component_of_wind_850", "v_component_of_wind_850")
PUBLISHED = ("hres", "neuralgcm_hres", "graphcast", "keisler", "persistence",
             "climatology")
LEAD_HOURS = np.arange(6, 241, 6)
DIMS = ("time", "prediction_timedelta", "longitude", "latitude")
CHUNK = 61                      # initialisations held in memory at once
CHECK_LEADS = (24, 72, 120, 240)
# Colour slots that follow a run from figure to figure, so the same run never
# changes colour when another one is added beside it.
PINNED = {"plain": 0, "big_insol_vt": 1}
# Legend names; a tag not listed here shows as "JCM <tag>".
NAMES = {"plain": "JCM plain", "big_insol_vt": "JCM + shipped term",
         "big_s7_insol_vt": "JCM + term, seed 7",
         "big": "JCM + term before climate fine-tune",
         "aimip_big_insol_vt": "JCM + term retrained on current physics",
         "hres": "IFS HRES", "neuralgcm_hres": "NeuralGCM",
         "keisler": "Keisler (2022)"}


def split(name):
    """'u_component_of_wind_850' -> ('u_component_of_wind', 850)."""
    var, level = name.rsplit("_", 1)
    return var, int(level)


def tidy(da):
    """Fixed dimension order, no leftover indexing coordinates."""
    return da.transpose(*DIMS).reset_coords(drop=True).astype(float)


def valid_times(inits, leads_h):
    """(time, prediction_timedelta) valid times for initialisations x leads."""
    inits = np.asarray(inits, dtype="datetime64[ns]")
    leads = np.asarray(leads_h).astype("timedelta64[h]")
    return xr.DataArray(inits[:, None] + leads[None, :],
                        dims=("time", "prediction_timedelta"),
                        coords={"time": inits,
                                "prediction_timedelta": np.asarray(leads_h)})


class Reference:
    """ERA5 truth and climatology for one field, held in memory (about 12 MB each)."""

    def __init__(self, ds):
        self.truth = ds["truth"]
        self.clim = ds["climatology"]
        self.longitude = ds["longitude"]
        self.latitude = ds["latitude"]

    def truth_at(self, valid):
        return tidy(self.truth.sel(valid_time=valid))

    def clim_at(self, valid):
        return tidy(self.clim.sel(hour=valid.dt.hour, dayofyear=valid.dt.dayofyear))

    def persistence(self, valid):
        held = self.truth.sel(valid_time=valid["time"])
        return tidy(xr.broadcast(held, valid)[0])


def load_reference(name, first_valid, last_valid):
    """The Reference for one field, cut from WB2's stores once and then read
    from WB_OUT_DIR/reference, so later scoring runs never touch the network."""
    path = os.path.join(OUT_DIR, "reference", f"{name}_{YEAR}.nc")
    if not os.path.exists(path):
        var, level = split(name)
        era = xr.open_zarr(ERA5, storage_options={"token": "anon"})
        clim = xr.open_zarr(CLIMATOLOGY, storage_options={"token": "anon"})
        ds = xr.Dataset({
            "truth": era[var].sel(level=level, time=slice(first_valid, last_valid))
                             .rename(time="valid_time"),
            "climatology": clim[var].sel(level=level)}).drop_vars("level").load()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ds.to_netcdf(path + ".tmp")
        os.replace(path + ".tmp", path)
    return Reference(xr.load_dataset(path))


def score(forecast_for, inits, ref):
    """WB2 RMSE and ACC by lead, pooling per-init scores over chunks of inits."""
    mse, acc = [], []
    for start in range(0, len(inits), CHUNK):
        valid = valid_times(inits[start:start + CHUNK], LEAD_HOURS)
        truth, clim = ref.truth_at(valid), ref.clim_at(valid)
        fc = forecast_for(valid)
        with xr.set_options(arithmetic_join="exact"), np.errstate(invalid="ignore"):
            mse.append(mse_per_init(fc, truth))
            acc.append(acc_per_init(fc, truth, clim))
    mse, acc = xr.concat(mse, "time"), xr.concat(acc, "time")
    # skipna=False: a diverged forecast must show up as NaN, not drop out.
    return np.sqrt(mse.mean("time", skipna=False)), acc.mean("time", skipna=False)


def rows_for(source, model, name, rmse, acc, n_inits):
    return [{"source": source, "model": model, "variable": name, "lead_h": int(h),
             "rmse": float(rmse.sel(prediction_timedelta=h)),
             "acc": float(acc.sel(prediction_timedelta=h)), "n_inits": n_inits}
            for h in rmse["prediction_timedelta"].values]


def on_reference_grid(da, ref):
    """Give the forecast ERA5's exact lon/lat labels, after checking they match.

    Float labels that differ in the last bit would otherwise make xarray drop
    the mismatched rows silently; scoring runs with arithmetic_join="exact" too.
    """
    for axis in ("longitude", "latitude"):
        np.testing.assert_allclose(da[axis].values, getattr(ref, axis).values,
                                   atol=1e-6,
                                   err_msg=f"forecast {axis} is not WB2's 64x32 grid")
    return da.assign_coords(longitude=ref.longitude.values,
                            latitude=ref.latitude.values)


def score_file(path, refs):
    # Each field is read into memory (about 240 MB for a full year) and the
    # file closed straight away: run_forecasts.py replaces it at every
    # checkpoint, which Windows refuses while a reader holds it open.
    with xr.open_dataset(path) as ds:
        tag, done = ds.attrs.get("tag", os.path.basename(path)), int(ds.attrs["done"])
        names, total = list(ds.data_vars), ds.sizes["time"]
    print(f"{tag}: scoring {done} of {total} initialisations", flush=True)
    rows = []
    for name in names:
        with xr.open_dataset(path) as ds:
            da = ds[name].isel(time=slice(0, done)).load()
        ref = refs[name]
        da = on_reference_grid(da, ref)
        bad = int((~np.isfinite(da)).any(("prediction_timedelta", "longitude",
                                           "latitude")).sum())
        if bad:
            print(f"  {name}: {bad} initialisations not finite; its scores are NaN",
                  flush=True)
        rmse, acc = score(lambda valid: tidy(da.sel(time=valid["time"])),
                          da["time"].values, ref)
        rows += rows_for("jcm", tag, name, rmse, acc, done)
    return rows


def published(model):
    """WB2's global scores for one model, downloaded once into WB_OUT_DIR/published."""
    rel = RESULTS.format(model=model, year=YEAR)
    path = os.path.join(OUT_DIR, "published", os.path.basename(rel))
    if not os.path.exists(path):
        import gcsfs
        os.makedirs(os.path.dirname(path), exist_ok=True)
        gcsfs.GCSFileSystem(token="anon").get(rel, path)
    ds = xr.load_dataset(path).sel(region="global")
    rows = []
    for name in FIELDS:
        var, level = split(name)
        if f"rmse.{var}" not in ds:
            continue
        rmse = ds[f"rmse.{var}"].sel(level=level)
        acc = ds[f"acc.{var}"].sel(level=level)
        for h in rmse["lead_time"].values:
            if h in LEAD_HOURS:
                rows.append({"source": "wb2", "model": model, "variable": name,
                             "lead_h": int(h), "rmse": float(rmse.sel(lead_time=h)),
                             "acc": float(acc.sel(lead_time=h)), "n_inits": np.nan})
    return rows


def check(refs, inits, table):
    """Our persistence and climatology scores beside WB2's, at a few leads."""
    rows = []
    for name, ref in refs.items():
        for model, make in (("persistence", ref.persistence),
                            ("climatology", ref.clim_at)):
            rmse, acc = score(make, inits, ref)
            rows += rows_for("check", model, name, rmse, acc, len(inits))
    ours = pd.DataFrame(rows).set_index(["model", "variable", "lead_h"])
    theirs = table[table.source == "wb2"].set_index(["model", "variable", "lead_h"])
    print("\nPipeline check against WB2's published scores (ours / WB2):")
    worst = 0.0
    for (model, name, h), r in ours.iterrows():
        if h not in CHECK_LEADS or (model, name, h) not in theirs.index:
            continue
        w = theirs.loc[(model, name, h)]
        rel = abs(r.rmse / w.rmse - 1.0)
        worst = max(worst, rel)
        print(f"  {model:12s} {name:24s} {h:4d} h  RMSE {r.rmse:10.4g} / {w.rmse:10.4g}"
              f"  ({100 * rel:.2f}%)   ACC {r.acc:6.3f} / {w.acc:6.3f}")
    print(f"  worst RMSE mismatch {100 * worst:.2f}%\n", flush=True)
    return rows


def ordered_tags(tags):
    return sorted(set(tags), key=lambda t: (t != "plain", t))


def colours(tags, series):
    """One colour per run. Plain and the shipped term keep their slots in every
    figure; any other run takes the next slot they leave free."""
    taken = {PINNED[t] for t in tags if t in PINNED}
    free = iter(c for i, c in enumerate(series) if i not in taken)
    return {t: series[PINNED[t]] if t in PINNED else next(free) for t in tags}


def plot(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, secondary, muted, grid = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    series = ("#2a78d6", "#eb6834", "#1baf7a")   # categorical slots 1 to 3, validated
    # Published models recede in grey; climatology is a flat reference level.
    reference = {"hres": ("-", muted), "neuralgcm_hres": ("-.", muted),
                 "keisler": ((0, (5, 2)), muted), "persistence": (":", muted),
                 "climatology": ("-", "#c3c2b7")}
    panels = (("geopotential_500", "Z500", "m²/s²", 1.0),
              ("temperature_850", "T850", "K", 1.0),
              ("specific_humidity_700", "Q700", "g/kg", 1000.0))
    ours = table[table.source == "jcm"]
    tags = ordered_tags(ours.model)
    if len(tags) > len(series):
        raise SystemExit(f"{len(tags)} JCM runs but {len(series)} validated colours; "
                         "plot fewer, or facet them")
    wb2 = table[table.source == "wb2"]

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True)
    fig.patch.set_facecolor("#fcfcfb")
    for col, (name, label, units, scale) in enumerate(panels):
        for row, metric in enumerate(("rmse", "acc")):
            ax = axes[row, col]
            ax.set_facecolor("#fcfcfb")
            factor = scale if metric == "rmse" else 1.0
            for model, (dash, color) in reference.items():
                d = wb2[(wb2.model == model) & (wb2.variable == name)]
                if len(d):
                    ax.plot(d.lead_h / 24, d[metric] * factor, color=color,
                            lw=1.25, ls=dash, label=NAMES.get(model, model))
            for tag, color in colours(tags, series).items():
                d = ours[(ours.model == tag) & (ours.variable == name)]
                ax.plot(d.lead_h / 24, d[metric] * factor, color=color, lw=2,
                        label=NAMES.get(tag, f"JCM {tag}"))
            ax.grid(color=grid, lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#c3c2b7")
            ax.tick_params(colors=muted, labelcolor=secondary)
            ax.set_xlim(0, 10)
            if row == 0:
                ax.set_title(label, color=ink, loc="left", fontsize=12)
                ax.set_ylim(bottom=0)
                ax.set_ylabel(f"RMSE ({units})", color=secondary)
            else:
                ax.set_ylim(top=1.0)
                ax.set_ylabel("ACC", color=secondary)
                ax.set_xlabel("lead time (days)", color=secondary)
    # Two legend rows: our runs on top, the published models under them.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    n_ref = len(handles) - len(tags)
    n = int(ours.n_inits.min()) if len(ours) else 0
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    for rows, y in ((slice(n_ref, None), 0.955), (slice(0, n_ref), 0.92)):
        fig.legend(handles[rows], labels[rows], loc="upper center",
                   ncol=max(len(labels[rows]), 1), frameon=False,
                   labelcolor=secondary, bbox_to_anchor=(0.5, y))
    fig.suptitle(f"WeatherBench 2, {YEAR} initialisations, 64x32 grid, global"
                 f" (JCM scored on {n})", color=ink, y=0.995)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def summary(table):
    ours = table[table.source == "jcm"]
    print("JCM at days 1, 3, 5, 10 (RMSE in WB2 units / ACC):")
    for tag in ordered_tags(ours.model):
        for name in FIELDS:
            d = ours[(ours.model == tag) & (ours.variable == name)].set_index("lead_h")
            if len(d):
                cells = "  ".join(f"{d.rmse[h]:.4g}/{d.acc[h]:.3f}"
                                  for h in (24, 72, 120, 240))
                print(f"  {tag:16s} {name:24s} {cells}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    inits = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31 12:00", freq="12h")
    # Persistence needs the analysis at the first initialisation as well.
    first_valid = inits[0]
    last_valid = inits[-1] + pd.Timedelta(hours=int(LEAD_HOURS[-1]))
    refs = {name: load_reference(name, first_valid, last_valid) for name in FIELDS}

    rows = [r for model in PUBLISHED for r in published(model)]
    if CHECK:
        rows += check(refs, inits.values, pd.DataFrame(rows))
    for path in sorted(glob.glob(os.path.join(OUT_DIR, f"wb2_forecasts_*_{YEAR}.nc"))):
        rows += score_file(path, refs)
    table = pd.DataFrame(rows)
    stem = os.path.join(OUT_DIR, f"wb2_scores_{YEAR}")
    table.to_csv(stem + ".csv", index=False)
    has_jcm = bool((table.source == "jcm").any())
    if has_jcm:
        summary(table)
        plot(table, stem + ".png")
    print(f"wrote {stem}.csv" + (f" and {stem}.png" if has_jcm else ""))


if __name__ == "__main__":
    main()
