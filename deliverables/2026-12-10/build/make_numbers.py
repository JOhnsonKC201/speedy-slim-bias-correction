"""Every number in progress_note.tex, as LaTeX macros in numbers.tex, plus the
one figure. Reads only the CSVs in data/ (written by refresh.sh)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).parent
DATA = HERE / "data"
TRAIN = "1979-2014 train"
RUNS = {"plain_slab": "Slab", "plain_slim": "Slim"}
HEADLINE = (("tas_annual", "TasAnn"), ("tas_DJF", "TasDJF"), ("tas_JJA", "TasJJA"),
            ("ta500", "Tfive"), ("hus700", "Q"))
EXTRA = (("ta850", "Teight"), ("pr", "Pr"))
INK, SECONDARY, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
COLOUR = {"ERA5": "#0b0b0b", "plain_slab": "#898781", "plain_slim": "#1baf7a"}


def macro(name: str, value: float, digits: int = 2) -> str:
    value = round(float(value), digits) + 0.0   # no "-0.000"
    return f"\\newcommand{{\\{name}}}{{{value:.{digits}f}}}"


def scores() -> pd.DataFrame:
    """RMSE of the 1979-2014 mean vs ERA5, rows = metric, columns = run."""
    head = pd.read_csv(DATA / "headline.csv").pivot(index="metric", columns="run",
                                                    values="value")
    met = pd.read_csv(DATA / "r1_metrics.csv").query("period == @TRAIN")
    extra = met.pivot(index="variable", columns="run", values="rmse").loc[[v for v, _ in EXTRA]]
    return pd.concat([head.loc[[m for m, _ in HEADLINE]], extra])


def main() -> None:
    lines = []
    sc = scores()
    for run, tag in RUNS.items():
        for m, short in HEADLINE + EXTRA:
            lines.append(macro(f"rm{short}{tag}", sc.loc[m, run]))

    budget = pd.read_csv(DATA / "r1_water_budget.csv").query(
        "period == @TRAIN and region == 'global'").set_index("run")
    lw = pd.read_csv(DATA / "land_water.csv").query("period == @TRAIN").set_index(["run", "region"])
    for run, tag in RUNS.items():
        lines += [macro(f"P{tag}", budget.loc[run, "P"]), macro(f"E{tag}", budget.loc[run, "E"]),
                  macro(f"LandP{tag}", lw.loc[(run, "land"), "P"]),
                  macro(f"LandE{tag}", lw.loc[(run, "land"), "E"])]
    slim, dry = lw.loc[("plain_slim", "land")], lw.loc[("plain_slim", "land_no_glacier")]
    lines += [macro("LandELandTile", slim["E_land"]), macro("Runoff", slim["runoff"]),
              macro("SoilWater", slim["soil_water"], 0),
              macro("SoilTrend", slim["soil_water_trend_per_decade"]),
              macro("Residual", slim["budget_residual"], 3),
              macro("SnowTrendLand", slim["snow_trend_per_decade"], 0),
              macro("SnowSink", slim["snow_trend_per_decade"] / 3652.5, 3),
              macro("SnowNoGlc", dry["snow"], 0),
              macro("SnowTrendNoGlc", dry["snow_trend_per_decade"], 1)]

    tr = pd.read_csv(DATA / "r1_trends.csv").set_index(["source", "region"])
    for src, tag in (("ERA5", "Era"), ("plain_slab", "Slab"), ("plain_slim", "Slim")):
        for region, r in (("land", "Land"), ("global", "Glob")):
            lines.append(macro(f"Trend{r}{tag}", tr.loc[(src, region),
                                                         "trend_1979_2014_K_per_decade"], 3))
    enso = pd.read_csv(DATA / "r1_enso.csv", index_col=0)["mean_corr_in_nino34_box"]
    lines += [macro("EnsoEra", enso["ERA5"]), macro("EnsoSlab", enso["plain_slab"]),
              macro("EnsoSlim", enso["plain_slim"])]

    for land_model, tag in (("slab", "Slab"), ("slim", "Slim")):
        w = pd.read_csv(DATA / f"warm_{land_model}.csv").set_index(["run", "variable", "region"])
        for exp, e in (("p2k", "Two"), ("p4k", "Four")):
            if (exp, "tas", "land") not in w.index:      # +4K SLIM still running
                continue
            lines += [macro(f"Warm{e}Land{tag}", w.loc[(exp, "tas", "land"), "delta"]),
                      macro(f"Warm{e}Glob{tag}", w.loc[(exp, "tas", "global"), "delta"]),
                      macro(f"LandRain{e}{tag}", w.loc[(exp, "pr", "land"), "percent"], 1)]

    sens = pd.read_csv(DATA / "sensitivity.csv").set_index("run")
    for run, tag in (("plain_slab", "Slab"), ("slim_x1", "One"), ("slim_x0.5", "Half"),
                     ("slim_x0.25", "Quarter")):
        lines += [macro(f"SensE{tag}", sens.loc[run, "land_E_mm_day"]),
                  macro(f"SensBias{tag}", sens.loc[run, "land_tas_bias_K"], 1),
                  macro(f"SensTas{tag}", sens.loc[run, "tas_annual"]),
                  macro(f"SensTfive{tag}", sens.loc[run, "ta500"])]

    (HERE / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figure(sc, tr)
    print(f"numbers.tex: {len(lines)} macros")


def figure(sc: pd.DataFrame, tr: pd.DataFrame) -> None:
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11, 3.4),
                                  gridspec_kw={"width_ratios": [2.4, 1, 1]})
    labels = ["tas\nannual", "tas\nDJF", "tas\nJJA", "T500", "q700\n(g/kg)", "T850", "P\n(mm/d)"]
    x = range(len(sc))
    for k, run in enumerate(RUNS):
        a.bar([i + (k - 0.5) * 0.38 for i in x], sc[run], 0.36, color=COLOUR[run],
              label="plain slab" if run == "plain_slab" else "plain SLIM")
    a.set_xticks(list(x), labels, fontsize=8)
    a.set_title("RMSE of the 1979-2014 mean vs ERA5 (K unless noted)", loc="left",
                fontsize=10, color=INK)
    a.legend(fontsize=8, frameon=False)

    srcs = ("ERA5", "plain_slab", "plain_slim")
    names = ("ERA5", "slab", "SLIM")
    b.bar(range(3), [tr.loc[(s, "land"), "trend_1979_2014_K_per_decade"] for s in srcs],
          0.6, color=[COLOUR[s] for s in srcs])
    b.set_xticks(range(3), names, fontsize=8)
    b.set_title("Land 2 m T trend,\n1979-2014 (K/decade)", loc="left", fontsize=10, color=INK)

    warm = [pd.read_csv(DATA / f"warm_{m}.csv").set_index(["run", "variable", "region"])
            .loc[("p2k", "tas", "land"), "delta"] for m in ("slab", "slim")]
    c.bar(range(2), warm, 0.6, color=[COLOUR["plain_slab"], COLOUR["plain_slim"]])
    c.axhline(2.0, color=SECONDARY, linewidth=0.8, linestyle=":")
    c.set_xticks(range(2), ("slab", "SLIM"), fontsize=8)
    c.set_title("Land 2 m T change\nunder +2 K SST (K)", loc="left", fontsize=10, color=INK)
    for ax in (a, b, c):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=SECONDARY, labelsize=8)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "summary.png", dpi=200)


if __name__ == "__main__":
    main()
