"""results.xlsx: every number in progress_note.pdf, one sheet per topic,
formatted to be read (fitted columns, centred, nothing cut off)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE.parent / "attachments" / "results.xlsx"
NAMES = {"plain_slab": "plain slab", "plain_slim": "plain SLIM", "slim_p2k": "SLIM +2 K SST",
         "ERA5": "ERA5", "slim_x1": "SLIM, resistance x1", "slim_x0.5": "SLIM, resistance x0.5",
         "slim_x0.25": "SLIM, resistance x0.25"}


def headline() -> pd.DataFrame:
    h = pd.read_csv(DATA / "headline.csv").pivot(index="metric", columns="run", values="value")
    label = {"tas_annual": "near-surface T, annual (K)", "tas_DJF": "near-surface T, DJF (K)",
             "tas_JJA": "near-surface T, JJA (K)", "ta500": "T 500 hPa (K)",
             "hus700": "q 700 hPa (g/kg)"}
    h = h.loc[list(label), ["plain_slab", "plain_slim"]].rename(columns=NAMES)
    h.index = [label[i] for i in h.index]
    return h.round(3).reset_index().rename(columns={"index": "RMSE of the 1979-2014 mean vs ERA5"})


def bias_rmse() -> pd.DataFrame:
    m = pd.read_csv(DATA / "r1_metrics.csv")
    return m.assign(run=m.run.map(NAMES)).round(3)


def land_water() -> pd.DataFrame:
    w = pd.read_csv(DATA / "land_water.csv")
    w = w.assign(run=w.run.map(NAMES), region=w.region.map(
        {"land": "land", "land_no_glacier": "land without SLIM glaciers"}))
    return w.rename(columns={
        "P": "P (mm/day)", "E": "E, grid box (mm/day)", "E_land": "E, SLIM land tile (mm/day)",
        "runoff": "runoff (mm/day)", "soil_water": "soil water (kg/m2)",
        "soil_water_trend_per_decade": "soil water trend (kg/m2 per decade)",
        "snow": "snow (kg/m2)", "snow_trend_per_decade": "snow trend (kg/m2 per decade)",
        "budget_residual": "P - E land - runoff - storage change (mm/day)"}).round(3)


def global_budget() -> pd.DataFrame:
    b = pd.read_csv(DATA / "r1_water_budget.csv")[["run", "period", "region", "P", "E",
                                                     "P_minus_E", "cap_source"]]
    return b.assign(run=b.run.map(NAMES)).rename(columns={
        "P": "P (mm/day)", "E": "E (mm/day)", "P_minus_E": "P - E (mm/day)",
        "cap_source": "positivity add-back (mm/day)"}).round(3)


def warming() -> pd.DataFrame:
    w = pd.concat([pd.read_csv(DATA / f"warm_{m}.csv").assign(land=name)
                   for m, name in (("slab", "slab"), ("slim", "SLIM"))])
    w["experiment"] = w.pop("run").map({"p2k": "+2 K SST", "p4k": "+4 K SST"})
    return w[["land", "experiment", "variable", "region", "delta", "units", "percent"]].round(3)


def trends_enso() -> pd.DataFrame:
    t = pd.read_csv(DATA / "r1_trends.csv").assign(source=lambda d: d.source.map(NAMES))
    e = pd.read_csv(DATA / "r1_enso.csv", index_col=0)["mean_corr_in_nino34_box"].rename(index=NAMES)
    t["ENSO rain correlation, Nino 3.4 box"] = t.source.map(e).where(t.region == "global")
    return t.round(3)


def sensitivity() -> pd.DataFrame:
    s = pd.read_csv(DATA / "sensitivity.csv")
    s = s.assign(run=s.run.map(NAMES)).rename(columns={
        "evap_res_scale": "evaporative resistance scale", "land_E_mm_day": "land E (mm/day)",
        "land_tas_bias_K": "land 2 m T bias vs ERA5 (K)", "tas_annual": "RMSE near-surface T (K)",
        "tas_DJF": "RMSE near-surface T, DJF (K)", "tas_JJA": "RMSE near-surface T, JJA (K)",
        "ta500": "RMSE T 500 hPa (K)", "hus700": "RMSE q 700 hPa (g/kg)"})
    s.insert(1, "period", "1979-1980")
    return s.round(3)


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
    sheets = {"Headline scores": headline(), "Bias and RMSE": bias_rmse(),
              "Land water": land_water(), "Global water budget": global_budget(),
              "SST warming response": warming(), "Trends and ENSO": trends_enso(),
              "Resistance sensitivity": sensitivity()}
    with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            fit(xw.sheets[name])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
