# AIMIP-style evaluation

This is the climate test proposed on 30 October 2026: run SPEEDY under the
AIMIP Phase 1 protocol (https://github.com/ai2cm/AIMIP, arXiv 2605.06944),
with and without a bias-correction term, and make the comparisons the AIMIP
paper makes. AIMIP prescribes observed monthly SST and sea ice for
October 1978 to January 2025. Training, including hyperparameter selection,
may use 1979-2014 only. The optional +2 K and +4 K runs shift SST uniformly
to test whether the model responds sensibly to a warmer ocean.

## Pipeline

| Step | Tool | Output |
|---|---|---|
| Forcing | `tools/build_aimip_forcing.py` wraps `tooling/aimip-forcing/prepare_forcing.py` (unchanged) in blocks of five years and writes control, +2 K and +4 K files | `forcing_aimip_t31_7810_2501{,_p2K,_p4K}.nc` |
| Run | `tools/run_aimip.py`, 00 UTC 1 Oct 1978 to 00 UTC 1 Jan 2025, `--term` optional | monthly means on T31 |
| Reference | `tools/era5_monthly_reference.py`, WeatherBench2 ERA5 64x32, 1979-2022 | monthly ERA5 |
| Diagnostics | `tools/aimip_diagnostics.py` | figures and CSVs |

Commands, as run on 19 November 2026 (WSL, CPU, jax 0.10.2, jax-gcm `dev`
at `7c55e295`):

```bash
python tools/build_aimip_forcing.py \
    --aimip-file ERA5-0.25deg-monthly-mean-forcing-1978-2024.nc \
    --out forcing_aimip_t31_7810_2501.nc --deltas 2,4
python tools/run_aimip.py --forcing forcing_aimip_t31_7810_2501.nc \
    --out aimip_plain_r1.nc
python tools/run_aimip.py --forcing forcing_aimip_t31_7810_2501_p2K.nc \
    --out aimip_plain_p2k.nc
python tools/run_aimip.py --forcing forcing_aimip_t31_7810_2501_p4K.nc \
    --out aimip_plain_p4k.nc
python tools/era5_monthly_reference.py --years 1979-2022 --out-dir era5_monthly
python tools/aimip_diagnostics.py \
    --era5 era5_monthly/era5_monthly_64x32_1979-2022.nc \
    --forcing forcing_aimip_t31_7810_2501.nc \
    --run plain=aimip_plain_r1.nc --run p2k=aimip_plain_p2k.nc \
    --run p4k=aimip_plain_p4k.nc --out-dir aimip_diag
```

The Zenodo forcing file is 4.6 GB (md5 `11cf22013db1e1d3494e67216c8de268`,
record 17065758, concept DOI 10.5281/zenodo.16782372).

## How the numbers are made

- The model saves daily means (`output_averages=True`) and they are folded
  into calendar-month means as the run goes (`bias_correction/monthly_means.py`),
  so a month is the mean over every model step in it. A month that did not
  get all its days is flagged `complete = False` and dropped by the
  diagnostics; that only affects the partial month at the very end.
- Pressure-level fields are interpolated from those daily means with the
  log-p method in `bias_correction/pressure_levels.py`.
- `tas` is SPEEDY's near-surface air temperature diagnostic `t0`, compared
  with ERA5 2 m temperature.
- ERA5 is interpolated from 64x32 onto the T31 Gaussian grid. Areas are
  cos(latitude) weighted. Land is a land fraction above one half.
- Anomalies are against each dataset's own 1979-2014 monthly climatology.

## Known limits

- **Land surface temperature is prescribed.** SPEEDY in jcm has no
  prognostic land model: the surface flux reads `forcing.stl_am`, and the
  builder tiles the packaged monthly land climatology onto every year
  (`land_model.stl_lm` in the output is a placeholder that nothing writes).
  Over land, near-surface air temperature can therefore follow the ocean
  only through advection. It carries no land-driven trend, and under +2 K /
  +4 K SST the land surface itself does not warm. jax-gcm #1157 can replay
  dated land temperatures from a control run, but that is still prescribed.
  Duncan's `experiments/aimip-speedy-check/RESULTS.md` raised this first.
- One ensemble member so far. AIMIP asks for five.
- T31 (about 417 km) is the coarsest resolution AIMIP accepts.
- The ERA5 reference ends with 2022, so the test-period scores cover
  2015-2022, not 2015-2024.
- The shipped term is not AIMIP-compliant: it trained on 1995-2015 and its
  recipe was chosen on 2016-2022. Only a term trained and selected on years
  up to 2014 belongs in an AIMIP comparison.
