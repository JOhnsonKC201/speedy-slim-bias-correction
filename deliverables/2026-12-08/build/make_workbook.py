"""results.xlsx: every number in progress_note.pdf, one sheet per topic,
formatted to be read (fitted columns, centred, nothing cut off)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE.parent / "attachments" / "results.xlsx"
NAMES = {"plain": "plain slab", "cz_s0": "column_zero s0", "cz_s7": "column_zero s7",
         "rain_s0": "rain s0", "rain_s7": "rain s7", "ERA5": "ERA5"}
FZ_NAMES = {"plain": "plain slab", "column_zero_s0": "column_zero s0",
            "column_zero_s7": "column_zero s7", "rain_s0": "rain s0", "rain_s7": "rain s7"}


def water_budget() -> pd.DataFrame:
    b = pd.concat([pd.read_csv(DATA / f"r1_{a}_water_budget.csv") for a in ("cz", "rain")])
    b = b.drop_duplicates(["run", "period", "region"])
    b = b.assign(run=b.run.map(NAMES)).rename(columns={
        "P": "SPEEDY precipitation", "E": "evaporation",
        "P_minus_E": "P - E (incl. term rain)", "term_source": "term water source before constraint",
        "cap_source": "positivity add-back", "term_rain": "term rain"})
    return b.round(3)


def headline() -> pd.DataFrame:
    fz = pd.read_csv(DATA / "falsifier.csv")
    t = fz.pivot(index="metric", columns="run", values="value")
    order = ["tas_annual", "tas_DJF", "tas_JJA", "ta500", "hus700", "P_total",
             "P_speedy", "E", "cap_water_flux"]
    label = {"tas_annual": "RMSE near-surface T, annual (K)", "tas_DJF": "RMSE near-surface T, DJF (K)",
             "tas_JJA": "RMSE near-surface T, JJA (K)", "ta500": "RMSE T 500 hPa (K)",
             "hus700": "RMSE q 700 hPa (g/kg)", "P_total": "precipitation incl. term rain (mm/day)",
             "P_speedy": "SPEEDY precipitation (mm/day)", "E": "evaporation (mm/day)",
             "cap_water_flux": "positivity add-back (mm/day)"}
    t = t.loc[order, list(FZ_NAMES)].rename(columns=FZ_NAMES)
    t.index = [label[i] for i in t.index]
    return t.round(3).reset_index().rename(columns={"index": "1979-2014, global"})


def verdict() -> pd.DataFrame:
    v = json.loads((DATA / "verdict.json").read_text())
    rows = []
    for arm, d in v.items():
        c = d["clauses"]
        rows.append({"arm": arm,
                     "1. precipitation below 90% of plain at either seed": "fails" if c["1_precip_below_90pct"] else "passes",
                     "precipitation as % of plain (s0, s7)": f"{100 * d['P_ratio']['0']:.1f}, {100 * d['P_ratio']['7']:.1f}",
                     "2. add-back above 0.05 mm/day": "fails" if c["2_cap_above_limit"] else "passes",
                     "3. fewer than 3 of 5 scores beat plain beyond seed spread": "fails" if c["3_fewer_than_3_wins"] else "passes",
                     "scores beating plain at both seeds": d["wins_both_seeds"],
                     "verdict": "refuted" if d["falsified"] else "not refuted"})
    return pd.DataFrame(rows)


def per_metric() -> pd.DataFrame:
    v = json.loads((DATA / "verdict.json").read_text())
    rows = [{"arm": arm, "score": m, "seed spread": w["spread"],
             "improvement s0": w["gain_s0"], "improvement s7": w["gain_s7"],
             "beats plain s0": "yes" if w["beats_s0"] else "no",
             "beats plain s7": "yes" if w["beats_s7"] else "no"}
            for arm, d in v.items() for m, w in d["wins"].items()]
    return pd.DataFrame(rows).round(3)


def warming() -> pd.DataFrame:
    frames = []
    for run in ("plain", "cz_s0", "cz_s7", "rain_s0", "rain_s7"):
        w = pd.read_csv(DATA / f"warm_{run}.csv").assign(term=NAMES[run])
        frames.append(w)
    w = pd.concat(frames)
    w["experiment"] = w.pop("run").map({"p2k": "+2 K SST", "p4k": "+4 K SST"})
    w = w[["term", "experiment", "variable", "region", "delta", "units", "percent"]]
    w["note"] = ""
    w.loc[w.term.str.startswith("rain") & (w.variable == "pr"), "note"] = \
        "SPEEDY rain only, term rain not included"
    return w.round(3)


def trends_enso() -> pd.DataFrame:
    t = pd.concat([pd.read_csv(DATA / f"r1_{a}_trends.csv") for a in ("cz", "rain")])
    t = t.drop_duplicates(["source", "region"]).assign(source=lambda d: d.source.map(NAMES))
    e = pd.concat([pd.read_csv(DATA / f"r1_{a}_enso.csv", index_col=0) for a in ("cz", "rain")])
    e = e[~e.index.duplicated()]["mean_corr_in_nino34_box"].rename(index=NAMES)
    t["ENSO rain correlation, Nino 3.4 box"] = t.source.map(e).where(t.region == "global")
    return t.round(3)


def fit(ws) -> None:
    head = PatternFill("solid", fgColor="E1E0D9")
    thin = Side(style="thin", color="C3C2B7")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = head
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = Border(bottom=thin)
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        body = max((len(str(c.value)) for c in col[1:] if c.value is not None), default=0)
        width = max(body, min(len(str(col[0].value)), 30)) + 3
        ws.column_dimensions[letter].width = width
    ws.row_dimensions[1].height = 45
    ws.freeze_panes = "A2"


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    sheets = {"Verdict": verdict(), "Headline scores": headline(),
              "Score vs seed spread": per_metric(), "Water budget": water_budget(),
              "SST warming response": warming(), "Trends and ENSO": trends_enso()}
    with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            fit(xw.sheets[name])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
