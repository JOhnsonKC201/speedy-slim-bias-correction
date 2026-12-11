# Bias-correction training and evaluation drivers

The scripts that produce and score a trained bias-correction term
(`../bias_correction/`, documented in `../docs/method-and-results.md`).
They are drivers, not library code: each one chdirs to the repo root, expects
a GPU for everything except the taper, the tables and the WeatherBench
forecasts, and is run once per
experiment rather than imported. Every argument that reproduces the shipped
term `terms/online_term_t31_big_insol_vt.npz` is given
below in full.

| stage | script | what it does | GPU |
|---|---|---|---|
| 0 | `build_era5_cache.py` | per-year ERA5 targets and nudged start states, on disk outside the repo (about 1.1 GB per year, resumable) | yes |
| 1 | `train_offline_multiyear.py` | supervised warm start on recorded nudging tendencies | yes |
| 2 | `train_online_multiyear.py` | rollout curriculum, backprop through 6 h, 12 h, 24 h and 48 h free runs | yes |
| 3 | `finetune_climatology.py` | fine-tune against a 30-day free-run climatology, optionally adding a context feature | yes |
| 4 | `add_surface_taper.py` | post-hoc near-surface temperature taper; makes a `_vt` term | no |
| 5 | `evaluate_term.py` | free run, mean fields, the five scorecard metrics against ERA5 | yes |
| | `holdout_table.py` | scorecard for every term in an eval directory, with the noise floors | no |
| | `perturb_term.py` | weight-perturbed copies of a term, to measure the perturbation floor | no |
| | `run_longeval.sh` | 21-year free run cut into 7-year blocks, the sampling floor | yes |

## Reproduce the shipped term

Run from the repo root. Each script also runs from any other directory, since
it resolves the root from its own location; `JCM_REPO` overrides that.

```bash
# 0. cache. Lives outside the repo, default ~/era5_cache_t31.
python tools/build_era5_cache.py --years 1995-2015
python tools/build_era5_cache.py --years 2016-2022   # held-out span

# 1. offline warm start
python tools/train_offline_multiyear.py \
    --years 1995-2015 --val-years 2016-2022 --hidden 256,256,256 \
    --out terms/offline_term_t31_big.npz

# 2. rollout curriculum. The update count matters, see below.
python tools/train_online_multiyear.py \
    terms/offline_term_t31_big.npz \
    terms/online_term_t31_big.npz \
    --years 1995-2015 --start-pool 21 --updates 500,500,500,250

# 3. climatology fine-tune, 30-day window, adding the insolation input
python tools/finetune_climatology.py \
    terms/online_term_t31_big.npz \
    terms/online_term_t31_big_insol.npz \
    --years 1995-2015 --start-pool 21 --n-steps 1440 --rollout-steps 48 \
    --lam 1.0 --updates 210 --lr 2.5e-5 --pole-floor 0.3 --context insol

# 4. surface taper, no GPU
CUDA_VISIBLE_DEVICES="" python tools/add_surface_taper.py \
    terms/online_term_t31_big_insol.npz \
    terms/online_term_t31_big_insol_vt.npz 0.7 1.0

# 5. score on the held-out years
M4_YEAR=2016 M4_DAYS=2645 M4_OUT_DIR=$PWD/eval_out_holdout \
    M4_TERM=terms/online_term_t31_big_insol_vt.npz \
    M4_TAG=big_insol_vt python tools/evaluate_term.py
python tools/holdout_table.py --dir eval_out_holdout
```

Drop `--context insol` in step 3 for the no-context term, or use
`--context fmask` for the land-mask term. Drop `--hidden 256,256,256` in
step 1 for the 8,352-parameter network.

Three settings were each found by a term going non-finite in the 450-day
evaluation while its training log looked healthy: the rollout stage needs
about 1750 updates, not a count scaled to the start pool; the climatology
window must be 30 days rather than 90 when the start pool spans 21 years
(90 days gives gradient norms of 1e5 to 1e7 and the loss rises); rollout starts
must be spread over the seasonal cycle as well as over years.

## Environment knobs

All drivers read the same variables, so one setting drives the chain. The
`M4_` prefix is the milestone the evaluator was written in and is kept because
every recorded run and the shell drivers use it.

| variable | default | meaning |
|---|---|---|
| `M4_TRUNC` | 31 | spectral truncation |
| `M4_DT_MIN` | 30 | model step in minutes |
| `M4_TERM` | the shipped term | `.npz` to evaluate; a comma-separated list evaluates the ensemble mean |
| `M4_TAG` | `term` | output tag for `eval_fields_<tag>.nc` |
| `M4_OUT_DIR` | `<repo>/eval_out` | where field files are read and written |
| `M4_YEAR`, `M4_DAYS` | 2001, 450 | run start year and length; the canonical protocol is pinned in `../bias_correction/eval_protocol.py` |
| `M4_REF_YEARS`, `M4_REF2_YEAR` | derived | ERA5 reference span and spot-check year |
| `M4_BLOCK_YEARS`, `M4_CHUNK_DAYS` | unset | score a long run in consecutive blocks; integrate it in segments |
| `JCM_REPO` | script location | repo root override |
| `JCM_ERA5_URL` | the 64x32 WeatherBench2 store | ERA5 source for the cache builder |

Shared GPUs: set `XLA_PYTHON_CLIENT_PREALLOCATE=false` (the training drivers
set it themselves) and pin a card with `CUDA_VISIBLE_DEVICES`.

## WeatherBench 2 forecasts

Medium-range forecasts scored the WeatherBench 2 way (Rasp et al. 2024), so
plain and corrected SPEEDY can sit next to the published models. A CPU is
enough: one 10-day forecast takes about 6.5 s, a year of 732 initialisations
about 80 minutes.

| script | what it does | GPU |
|---|---|---|
| `run_forecasts.py` | 10-day forecasts from ERA5 at every 00 and 12 UTC of a year, 6-hourly, on 500/700/850 hPa, regridded to the WB2 64x32 grid; resumable | no |
| `score_forecasts.py` | RMSE and ACC by lead against WB2's ERA5 and 1990-2019 climatology, beside the published WB2 scores; CSV and figure | no |

```bash
python tools/run_forecasts.py                       # plain SPEEDY, 2020
WB_TERM=terms/online_term_t31_big_insol_vt.npz WB_TAG=big_insol_vt \
    python tools/run_forecasts.py
WB_CHECK=1 python tools/score_forecasts.py          # wb2_out/wb2_scores_2020.csv and .png
```

`WB_CHECK=1` first scores persistence and climatology through the same path
and prints them beside the published numbers. For 2020 the RMSE agrees to
0.00% at the printed precision and ACC to within 0.003, on all five fields.
Initial conditions are the 64x32 ERA5 store regridded to T31, and the
boundary conditions are the SST climatology the free runs use; both are pilot
choices to state next to any score. Each script's docstring lists its `WB_`
variables.

Taking ERA5's own states through the same path (regrid to T31, sigma levels,
back to pressure levels and 64x32) already costs 110 m2/s2 on Z500, 0.85 K on
T850, 0.52 g/kg on Q700 and 1.5 / 1.2 m/s on u850 / v850, so that much of
every early-lead JCM error is the representation, not the forecast.

First results, 2020, all 732 initialisations, on jax-gcm dev physics
(30 Oct 2026). Plain SPEEDY reaches a Z500 ACC of 0.61 at day 5 (IFS HRES
0.94) and stays under climatology's Z500 RMSE until about day 7. The shipped
term lowers the skill: Z500 ACC 0.40 at day 5, and T850 and the 850 hPa winds
are worse at every lead. Its humidity RMSE is lower after day 2, but only
because the time-mean moist bias halves (1.16 to 0.58 g/kg at day 5); the
part of the error that varies between forecasts does not change. The term
writes temperature and humidity tendencies only, so the winds move through
the dynamics alone.

The climatology fine-tune is not what costs the skill. The stage-2 term
(`terms/online_term_t31_big.npz`, tag `big`, run with `WB_OUT_DIR` set to
`wb2_out/ablation`) scores about the same as the shipped one: Z500 ACC 0.37
at day 5. Before the fine-tune it removes more of the T850 bias (2.82 to
1.72 K at day 5; 2.87 after it), but in both versions the part of the error
that varies between forecasts grows: at day 5, Z500 606 to 734 m2/s2, T850
3.28 to 3.92 K, u850 4.74 to 5.47 m/s. Both terms were trained on the July
physics (jax-gcm `748413a`); how they forecast on that physics is not
measured yet.

## Measuring the floors before ranking two terms

A 7-year free-run mean carries the model's own internal variability, so a
difference between two terms is only a result if it clears the floors.
`perturb_term.py` measures the weight-perturbation floor, `run_longeval.sh`
the sampling floor from consecutive blocks of one long run, and
`holdout_table.py` reports both next to the seed spread and runs a paired
within-seed comparison. On the 2016-2022 holdout the perturbation floor is
0.06 to 0.12 K, the 7-year block floor 0.02 to 0.06 K, and reseeding the same
recipe moves 500 hPa by up to 2.8 K. Comparisons against plain SPEEDY clear all
of these by a wide margin; rankings between corrected terms mostly do not.

## Training on jax-gcm v3, and the AIMIP split

The training chain above was written for the pre-v3 model (365-day calendar,
humidity in g/kg in the model state). On v3 it changed in three ways, all
covered by the fast tests:

- **Real calendar.** The cache keeps 29 February and stores the first 365 days
  of each year from 00 UTC 1 January; every ERA5 slot and every saved state is
  labelled with its true date (`era5_data`, `era5_cache`, cache version 3).
- **Each start runs from its own date.** v3's `Model.run_from_state` resets
  every run to `model.start_time`, so the elapsed `sim_time` the old drivers
  carried inside the dycore state is ignored. The online and fine-tune drivers
  now wrap each start as `online_training.RolloutStart(state, time)` and the
  losses run it through `run_from_state_with_carry` from that date. This also
  retires the two alignment defects of the 365-day chain: the per-year
  insolation drift into January and the fixed 2001 start of every rollout.
- **Units.** The model state carries q in kg/kg since jax-gcm #666; the cache,
  the targets and the network stay in g/kg. The nudging target is converted to
  kg/kg, saved states and loss predictions back to g/kg, all through
  `TERM_Q_PER_STATE_Q`.

`--forcing-file` on `build_era5_cache.py`, `train_offline_multiyear.py`,
`train_online_multiyear.py` and `finetune_climatology.py` swaps the SPEEDY SST
climatology for a jcm forcing file read with `by_date_interp`, in practice the
AIMIP observed-SST file from `tooling/aimip-forcing/prepare_forcing.py`. Its
name is recorded in each cached year's manifest, so a cache nudged under one
SST is never read by a run under the other. The default is unchanged.

AIMIP allows training and every selection decision on 1979-2014 only. The
AIMIP-compliant retrain therefore trains on 1995-2009 and holds out 2010-2014
for validation and selection, the same recipe as the shipped term with the
start pool scaled from 21 to 15 years:

```bash
F=/path/to/forcing_aimip_t31_7810_2501.nc
C=/path/to/era5_cache_aimip
python tools/build_era5_cache.py --years 1995-2014 --root $C --forcing-file $F
python tools/train_offline_multiyear.py --years 1995-2009 --val-years 2010-2014 \
    --hidden 256,256,256 --root $C --forcing-file $F --max-year 2014 \
    --out terms/offline_term_t31_aimip_big.npz
python tools/train_online_multiyear.py terms/offline_term_t31_aimip_big.npz \
    terms/online_term_t31_aimip_big.npz --years 1995-2009 --start-pool 15 \
    --updates 500,500,500,250 --cache-root $C --forcing-file $F --max-year 2014
python tools/finetune_climatology.py terms/online_term_t31_aimip_big.npz \
    terms/online_term_t31_aimip_big_insol.npz --years 1995-2009 \
    --start-pool 15 --n-steps 1440 --rollout-steps 48 --lam 1.0 --updates 210 \
    --lr 2.5e-5 --pole-floor 0.3 --context insol --cache-root $C \
    --forcing-file $F --max-year 2014
CUDA_VISIBLE_DEVICES="" python tools/add_surface_taper.py \
    terms/online_term_t31_aimip_big_insol.npz \
    terms/online_term_t31_aimip_big_insol_vt.npz 0.7 1.0
```

Nothing after 2014 may enter this chain, including the choice between
candidate terms: score candidates on 2010-2014, and use 2015 onward only for
the final AIMIP test. `--max-year 2014` makes each training driver refuse a
later year in `--years` or `--val-years` before it reads any data. The flag
was added after the 19 November retrain, which used exactly these spans
without it.
