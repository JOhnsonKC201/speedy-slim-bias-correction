"""Score the water-constraint retrain's preregistered falsifier (EXPERIMENT.md).

Reads the AIMIP r1 files of plain slab-land SPEEDY and of each arm at seeds 0
and 7, and writes falsifier.csv (every number behind the verdict) and
verdict.json (which clauses fire, per arm). Usage (any cwd):

    python tools/score_falsifier.py \\
        --era5 /root/jcm/era5_monthly/era5_monthly_64x32_1979-2022.nc \\
        --plain /root/jcm/aimip_out/aimip_plain_slab_r1.nc \\
        --arm column_zero=/root/jcm/aimip_out/aimip_term_slab_cz_s{seed}_r1.nc \\
        --arm rain=/root/jcm/aimip_out/aimip_term_slab_rain_s{seed}_r1.nc \\
        --out-dir /root/jcm/aimip_diag_water
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bias_correction import falsifier as fz  # noqa: E402
from tools.aimip_diagnostics import era5_on_model_grid, load_run  # noqa: E402

SEEDS = (0, 7)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--era5", required=True)
    p.add_argument("--plain", required=True)
    p.add_argument("--arm", action="append", required=True,
                   help="NAME=PATH with {seed} where the seed goes")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    plain = load_run(a.plain)
    era = era5_on_model_grid(a.era5, plain.lat, plain.lon)
    plain_m = fz.headline_metrics(plain, era)
    plain_p = fz.total_precip(plain)
    rows = [{"run": "plain", "metric": k, "value": v} for k, v in plain_m.items()]
    rows.append({"run": "plain", "metric": "P_total", "value": plain_p})
    verdicts = {}
    for item in a.arm:
        name, pattern = item.split("=", 1)
        metrics, precip, cap = {}, {}, {}
        for seed in SEEDS:
            run = load_run(pattern.format(seed=seed))
            metrics[seed] = fz.headline_metrics(run, era)
            precip[seed] = fz.total_precip(run)
            cap[seed] = fz.global_mean_mm_day(run, "cap_water_flux")
            tag = f"{name}_s{seed}"
            rows += [{"run": tag, "metric": k, "value": v}
                     for k, v in metrics[seed].items()]
            rows += [{"run": tag, "metric": "P_total", "value": precip[seed]},
                     {"run": tag, "metric": "P_speedy",
                      "value": fz.global_mean_mm_day(run, "pr")},
                     {"run": tag, "metric": "E",
                      "value": fz.global_mean_mm_day(run, "evspsbl")},
                     {"run": tag, "metric": "cap_water_flux", "value": cap[seed]}]
        wins = fz.wins_over_plain(plain_m, metrics[0], metrics[7])
        verdicts[name] = {**fz.verdict(plain_p, precip, cap, wins),
                          "P_ratio": {s: precip[s] / plain_p for s in SEEDS},
                          "cap": cap, "wins": wins}

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(a.out_dir, "falsifier.csv"), index=False)
    with open(os.path.join(a.out_dir, "verdict.json"), "w") as f:
        json.dump(verdicts, f, indent=2, default=float)
    print(table.pivot(index="metric", columns="run", values="value")
          .round(3).to_string())
    print(json.dumps(verdicts, indent=2, default=float))
    print("wrote", a.out_dir)


if __name__ == "__main__":
    main()
