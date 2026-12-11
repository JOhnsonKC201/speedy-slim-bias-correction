"""Every number in progress_note.tex, as LaTeX macros in numbers.tex, plus the
one figure. Reads only the CSVs in data/ (copied from WSL
/root/jcm/aimip_diag_water and /root/jcm/aimip_diag_slab by refresh.sh)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).parent
DATA = HERE / "data"
RUNS = ("plain", "column_zero_s0", "column_zero_s7", "rain_s0", "rain_s7")
SHORT = {"plain": "Plain", "column_zero_s0": "CzA", "column_zero_s7": "CzB",
         "rain_s0": "RainA", "rain_s7": "RainB"}
LABEL = {"plain": "plain slab", "column_zero_s0": "column_zero s0",
         "column_zero_s7": "column_zero s7", "rain_s0": "rain s0",
         "rain_s7": "rain s7"}
METRICS = (("tas_annual", "TasAnn"), ("tas_DJF", "TasDJF"), ("tas_JJA", "TasJJA"),
           ("ta500", "Tfive"), ("hus700", "Q"))
INK, SECONDARY, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
COLOUR = {"plain": "#898781", "column_zero_s0": "#2a78d6",
          "column_zero_s7": "#8fb8ea", "rain_s0": "#eb6834", "rain_s7": "#f4ad8a"}


def macro(name: str, value: float, digits: int = 2) -> str:
    value = round(float(value), digits) + 0.0   # no "-0.000"
    return f"\\newcommand{{\\{name}}}{{{value:.{digits}f}}}"


def main() -> None:
    fz = pd.read_csv(DATA / "falsifier.csv").pivot(index="metric", columns="run",
                                                    values="value")
    verdict = json.loads((DATA / "verdict.json").read_text())
    budget = pd.concat([pd.read_csv(DATA / f"r1_{a}_water_budget.csv")
                        for a in ("cz", "rain")]).drop_duplicates(["run", "period", "region"])
    glob = budget.query("period == '1979-2014 train' and region == 'global'").set_index("run")
    lines = []
    for run in RUNS:
        s = SHORT[run]
        for m, tag in METRICS:
            lines.append(macro(f"rm{tag}{s}", fz.loc[m, run]))
        lines.append(macro(f"P{s}", fz.loc["P_total", run]))
    btag = {"plain": "plain", "column_zero_s0": "cz_s0", "column_zero_s7": "cz_s7",
            "rain_s0": "rain_s0", "rain_s7": "rain_s7"}
    for run in RUNS:
        row, s = glob.loc[btag[run]], SHORT[run]
        rain = 0.0 if pd.isna(row["term_rain"]) else row["term_rain"]
        lines += [macro(f"Ps{s}", row["P"]), macro(f"Rain{s}", rain),
                  macro(f"E{s}", row["E"]), macro(f"PmE{s}", row["P_minus_E"], 3),
                  macro(f"Cap{s}", row["cap_source"], 3)]
        if not pd.isna(row["term_source"]):
            lines.append(macro(f"Src{s}", row["term_source"]))
    for arm, tag in (("column_zero", "Cz"), ("rain", "Rain")):
        v = verdict[arm]
        lines += [macro(f"Pratio{tag}A", 100 * v["P_ratio"]["0"], 1),
                  macro(f"Pratio{tag}B", 100 * v["P_ratio"]["7"], 1),
                  f"\\newcommand{{\\Wins{tag}}}{{{v['wins_both_seeds']}}}"]
    # Uniform SST warming, land and global near-surface T, land rain.
    for run, tag in (("plain", "Plain"), ("cz_s0", "CzA"), ("cz_s7", "CzB"),
                     ("rain_s0", "RainA"), ("rain_s7", "RainB")):
        w = pd.read_csv(DATA / f"warm_{run}.csv").set_index(["run", "variable", "region"])
        for exp, e in (("p2k", "Two"), ("p4k", "Four")):
            lines += [macro(f"Warm{e}Land{tag}", w.loc[(exp, "tas", "land"), "delta"]),
                      macro(f"Warm{e}Glob{tag}", w.loc[(exp, "tas", "global"), "delta"])]
        lines.append(macro(f"LandRainTwo{tag}", w.loc[("p2k", "pr", "land"), "percent"], 1))
    enso = pd.concat([pd.read_csv(DATA / f"r1_{a}_enso.csv", index_col=0)
                      for a in ("cz", "rain")])
    enso = enso[~enso.index.duplicated()]["mean_corr_in_nino34_box"]
    for k, tag in (("ERA5", "Era"), ("plain", "Plain"), ("cz_s0", "CzA"),
                   ("cz_s7", "CzB"), ("rain_s0", "RainA"), ("rain_s7", "RainB")):
        lines.append(macro(f"Enso{tag}", enso[k]))
    (HERE / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figure(fz, glob, btag)
    print(f"numbers.tex: {len(lines)} macros")


def figure(fz: pd.DataFrame, glob: pd.DataFrame, btag: dict) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6),
                               gridspec_kw={"width_ratios": [1, 1.6]})
    x = range(len(RUNS))
    p_own = [glob.loc[btag[r], "P"] for r in RUNS]
    rain = [0.0 if pd.isna(glob.loc[btag[r], "term_rain"]) else glob.loc[btag[r], "term_rain"]
            for r in RUNS]
    evap = [glob.loc[btag[r], "E"] for r in RUNS]
    a.bar([i - 0.2 for i in x], p_own, 0.38, color=[COLOUR[r] for r in RUNS],
          label="SPEEDY precipitation")
    a.bar([i - 0.2 for i in x], rain, 0.38, bottom=p_own, color="white",
          edgecolor=[COLOUR[r] for r in RUNS], hatch="///", label="term rain")
    a.bar([i + 0.2 for i in x], evap, 0.38, color="#c3c2b7", label="evaporation")
    ticks = {"plain": "plain\nslab", "column_zero_s0": "column\nzero s0",
             "column_zero_s7": "column\nzero s7", "rain_s0": "rain\ns0",
             "rain_s7": "rain\ns7"}
    a.set_xticks(list(x), [ticks[r] for r in RUNS], fontsize=8)
    a.set_ylabel("mm/day")
    a.set_title("Water budget, 1979-2014 global mean", loc="left", fontsize=10, color=INK)
    a.legend(fontsize=7, frameon=False, loc="upper left")
    width = 0.16
    for k, run in enumerate(RUNS):
        vals = [fz.loc[m, run] for m, _ in METRICS]
        b.bar([i + (k - 2) * width for i in range(len(METRICS))], vals, width,
              color=COLOUR[run], label=LABEL[run])
    b.set_xticks(range(len(METRICS)),
                 ["tas annual\n(K)", "tas DJF\n(K)", "tas JJA\n(K)", "T500\n(K)",
                  "q700\n(g/kg)"], fontsize=8)
    b.set_title("RMSE of the 1979-2014 mean vs ERA5 (lower is better)",
                loc="left", fontsize=10, color=INK)
    b.legend(fontsize=7, frameon=False, ncol=3, loc="upper right")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=SECONDARY, labelsize=8)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "summary.png", dpi=200)


if __name__ == "__main__":
    main()
