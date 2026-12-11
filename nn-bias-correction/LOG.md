# LOG — nn-bias-correction

## 2026-09-19 conflict-resolution session
Retrofitted into the experiment schema (`retrofitted: true`, `state: done`)
while merging the restructured `main` into PR #19. Moved from repository root
to `experiments/` with history preserved; no code changes, `_paths.py`
resolves the project root from its own location so drivers are unaffected.
Verdict and basis sourced from `docs/method-and-results.md` and
`terms/TERMS_README.md`; no preregistration content was invented for this
pre-schema work (trained and scored July–September 2026 against jax-gcm dev
as of `748413a`, proposed as jax-gcm PR #764 and relocated here at Duncan's
request). The trained terms in `terms/` are the deliverable and are declared
under `artifacts:` in the frontmatter, using the validator support added in
the same PR. The flagged follow-up (re-score against current dev physics,
then the two P1 training-data alignment fixes) is new work: preregister it,
set `retrofitted: false`, and re-enter the ladder at `scoping` when picked up.

## 2026-11-16 experiment-manager session
Reopened at Duncan's request (not done). `retrofitted: true` to `false`,
`state: done` to `scoping`, per the CLAUDE.md rule for a retrofitted
experiment that is picked up again. The pre-schema verdict and its basis were
moved verbatim from the frontmatter to the body ("Record to 2026-09-19"),
since the frontmatter verdict now belongs to the reopened question. The
hypothesis is a draft written from the follow-up flagged in the Notes (the
re-score against current dev physics); Johnson has not seen it. No other
preregistration field was filled, no code touched, no compute spent.
Blocked on nothing. Next: Johnson confirms the hypothesis and scopes the
re-score.

## 2026-12-04 session (Johnson's laptop, WSL CPU; no GPU-hours spent)
EXPLORATORY throughout: nothing below is a finding of this experiment, and
none of it was preregistered. Recorded here so the later preregistration can
cite it honestly as motivation.

Earlier laptop runs, recorded for the first time:
- 2026-10-30, re-score of the shipped term on jax-gcm dev physics, 2016-2022,
  cos-lat RMS (surf ann/DJF/JJA, T500, q): plain 2.93/3.12/3.23/3.62/1.83;
  seed 0 2.94/3.11/3.59/2.69/0.96 (beats plain 3/5); seed 7
  2.88/3.32/3.44/4.01/1.11 (2/5). This contradicts the 2026-11-16 draft
  hypothesis ("all five, without retraining").
- 2026-11-19, AIMIP free runs (prescribed land, old jax-gcm): plain global
  P 2.77 = E 2.77 mm/day over 1979-1980; the shipped term P 0.29, E 3.14 and
  an AIMIP-split retrain P 0.30, E 3.53. The term removes water vapour
  directly, a water sink. Duncan (2026-12-03) asked for a hard
  water-conservation constraint and the SPEEDY land model.

Code (uncommitted, branch water-constraint): jax-gcm 3.1.0 (slab land by
default); `water_constraint` on the term ("none" | "column_zero"), saved in
the .npz only when set; offline stage trains through it; `run_aimip.py`
writes `term_water_flux` and `cap_water_flux`; the ERA5 cache records its
land model and a manifest without one reads as prescribed. 294 fast tests.

12-04 probes, all exploratory:
- A uniform column shift broke stage 1 (2003-04 smoke on the prescribed-land
  cache: MSE ratio 7.3, against 0.626 unconstrained): SPEEDY's q-tendency
  scale falls about 2000x to the top level. Spreading the correction by
  dsigma times the squared output scale gave 0.665 train, 0.672 held-out 2010.
- 20-day cold start, days 11-20, global mm/day (P, E, term's own source,
  positivity add-back): plain 1.83, 1.96, n/a, 0.000; November term free
  0.55, 3.14, -3.21, 0.000; same term with column_zero at test time 2.90,
  3.10, -5.78 (all removed), 0.033.
- Launched: the same term free and column_zero on slab land for 1978-10 to
  1981-01, and plain slab-land SPEEDY AIMIP r1, p2K, p4K (driver
  /root/jcm/water_check/launch_1204.sh, logs beside it).

Proposed preregistration for the retrain claim, for Johnson to confirm:
`decisions/2026-12-04-water-constraint-preregistration.md`. Blocked on: lab
server access (ds-serv8 rejects the summer key; restore asked of Duncan on Slack, 2026-12-04 06:06).
- 06:27, exploratory: the 2-year AIMIP pair (1979-1980, slab land, November
  AIMIP-split term). Global mm/day, P / E / P-E / term's own source /
  positivity add-back: term free 0.290 / 3.504 / -3.214 / -3.214 / 0.006;
  same term with column_zero at test time 2.585 / 2.560 / 0.025 / -6.245 /
  0.019 (plain prescribed-land reference 2.773 / 2.773 / 0.000). The water
  budget closes, but the state drifts warm and moist: 1979-1980 mean bias
  T500 +3.70 K (term free +0.29, plain prescribed -1.27), q700 +1.60 g/kg
  (-0.35, +0.61), tas +2.03 K (+0.57, +0.52). The term was trained to remove
  water; blocking only that keeps its heating and lets the moisture pile up.
  Reading (a hypothesis): the constraint must be trained through, not bolted
  on, which is what the retrain arms do. Plain slab-land r1 for the same
  years is still running.
- 2026-12-04 ~07:00: the three plain slab-land AIMIP runs (r1, +2K, +4K)
  on the laptop were stopped when Windows ran low on memory (three runs at
  ~3.8 GB each inside WSL); run_aimip.py writes only at the end, so no output.
- 2026-12-05: ds-serv8 login restored (Windows OpenSSH + ssh-agent). Home
  (/) is 100% full and there is still no /scr/johnsonkc201 (needs root).
- 2026-12-06 05:56 (server clock): the same three plain slab-land runs
  relaunched on ds-serv8 CPUs, same code (water-constraint working tree),
  same forcing (md5 checked) and identical package pins (CPU jaxlib 0.10.2).
  Code and outputs in ~/jcm31, the venv in /dev/shm (volatile stopgap until
  /scr exists). About 8 min per simulated year, ~6 h per run. Note on
  `term_water_flux`: it records the term's column source BEFORE the
  constraint, by design, so the -6.2 above is what the network tries to
  remove; after the projection the column total is zero by construction.

## 2026-12-06  owner
Preregistration adopted (option A of decisions/2026-12-04-water-constraint-preregistration.md):
the November re-score hypothesis ("the shipped term beats plain SPEEDY on all
five metrics without retraining") is retired, since the 10-30 laptop re-score
(exploratory) already had it at 3/5 and 2/5 and the 11-19 AIMIP runs showed the
terms are a water sink. EXPERIMENT.md now carries the water-constrained retrain
claim and moves to state smoke. Slab-land ERA5 cache rebuild for 1995-2014
started on the laptop (WSL, alone, ERA5 targets reused from
/root/jcm/era5_cache_aimip, output /root/jcm/era5_cache_aimip_slab). The
ds-serv8 July cache (~/era5_cache_t31) is cache_version 2 and cannot be reused,
and ds-serv8 reaches the WB2 store at ~250 KB/s, so the cache is built on the
laptop. Next: formal smoke for both arms on the new cache.

## 2026-12-06  analyst
Plain slab-land SPEEDY baseline (jax-gcm 3.1, AIMIP r1/+2K/+4K, ds-serv8
CPU, all exit 0; diagnostics by tools/aimip_diagnostics.py, outputs in WSL
/root/jcm/aimip_diag_slab, compared with the November prescribed-land runs in
/root/jcm/aimip_diag). Baseline numbers, not a test of this experiment's claim.
- Water budget closes: 1979-2014 global P 2.787, E 2.788 mm/day; positivity
  add-back 0.002. Land P - E +0.90, ocean -0.35.
- Land 2 m temperature trend 1979-2014: 0.130 K/decade (prescribed 0.112,
  ERA5 0.300). Slab land barely helps the historical land trend.
- Uniform SST warming, land near-surface T response: +2K 2.08 K (prescribed
  1.54), +4K 4.29 K (prescribed 3.21); land surface T +1.78 / +3.65 K
  (prescribed +0.11 / +0.21). Land rain now rises with warming: +6.2% / +14.1%
  (prescribed -9.8% / -17.2%). The prescribed land was what suppressed the
  land response.
- Skill against ERA5, 1979-2014 cos-lat RMSE (prescribed -> slab): tas 2.43 ->
  2.63 K, ta850 3.00 -> 2.93 K, ta500 1.83 -> 1.53 K, hus700 1.05 -> 1.10 g/kg,
  pr 1.77 -> 1.75 mm/day. Mean tas bias +0.43 -> +0.72 K. ENSO rain
  correlation in the Nino 3.4 box 0.52 (ERA5 0.67).

## 2026-12-06  builder
Smoke v1 (configs/smoke-water-constraint.yaml) FAILED, both arms; recorded in
runs/manifest.jsonl.
- column_zero: stage 1 fine (held-out ratio 0.672), but the one-month AIMIP
  run of the stage-1 term stopped at output with q above the 0.05 kg/kg sanity
  limit. Exploratory daily probe (1979-01, global precipitable water, kg/m2,
  day 1 / 19 / 31): plain 4.3 / 20.7 / 20.8; column_zero term 5.1 / 19.8 / 54.3
  (runaway moistening); rain term 5.1 / 13.8 / 13.4 (too dry).
- rain: stage 1 crashed writing the stats file (out_scale has the extra rain
  slot); fixed in 9e971eb with a test.
Reading: the one-month check was the wrong test for an offline-only term, which
the training script itself documents as unstable in a free run; the online
stage is what fixes that. The direction is still informative and is a
hypothesis, not a finding: blocked from deleting water, the column_zero net
piles it up; the rain net rains it out, like the 2-year test-time runs.
Smoke v2 (configs/smoke-water-constraint-v2.yaml, new file, same criteria)
runs the one-month check on the term the full seed-0 chain produces, per arm;
seed 7 runs only if both arms pass. Queue started 20:06 on the laptop GPU
(WSL capped at 7 GB, Windows had 3.8 GB free beside another job).

## 2026-12-06T23:10  builder
Smoke v2, column_zero seed 0: FAILED its preregistered criterion (one-month
cap_water_flux 0.064 mm/day > 0.05); finite; recorded in runs/manifest.jsonl.
Seed 7 is not run. The term: terms/online_term_t31_aimip_slab_cz_s0_insol_vt.npz
(stage 1 held-out ratio 0.477; chain ~2 h on the laptop GPU).
Exploratory, ds-serv8, 1979-01 to 06 monthly global mm/day, P / E / cap,
plain vs this term: Jan 1.51/2.50/0.000 vs 2.37/3.14/0.064; Feb 2.47/2.40/0.001
vs 2.31/2.33/0.026; Mar 2.63/2.59/0.003 vs 2.23/2.22/0.032; Apr 2.75/2.77/0.003
vs 2.26/2.27/0.016; May 2.81/2.83/0.002 vs 2.58/2.56/0.015; Jun 2.87/2.90/0.001
vs 2.64/2.63/0.018. Reading (a hypothesis): January is mostly the cold-start
spin-up; after it the add-back is 0.015-0.03 (under 0.05, about 10x plain: a
small leak through the positivity cap, ~1% of P), and P runs 6-13% below plain.
The criterion is NOT changed here; whether a spun-up check window is a fair
smoke criterion is the owner's call. Exploratory full AIMIP r1/+2K/+4K of this
term started on ds-serv8 (~/jcm31/out/aimip_term_slab_cz_s0_*.nc).

## 2026-12-06T23:30  owner
Decision: smoke v3 (configs/smoke-water-constraint-v3.yaml), set after seeing
v2 and disclosed as such. Same 0.05 mm/day add-back limit, checked on the
February-June mean after a January spin-up, because v2's one-month window is
the cold-start moistening (plain SPEEDY's own P and E differ by 1 mm/day that
month). The long-run falsifier is unchanged. Queue jcm-retrain-v3: after the
rain seed-0 chain, a six-month check of both seed-0 terms; if both pass, seed 7
for both arms, each term sent to ds-serv8 for AIMIP r1/+2K/+4K as it finishes.

## 2026-12-07T01:00  builder
Smoke v2, rain seed 0: FAILED (one-month cap_water_flux 0.055 > 0.05;
SPEEDY P 0.54 + term rain 1.98, E 3.15); recorded late in runs/manifest.jsonl.
Smoke v3: PASSED both arms. Feb-Jun 1979 global means, mm/day:
column_zero s0 cap 0.0205, P 2.416, E 2.415; rain s0 cap 0.0207, SPEEDY P
0.401 + term rain 3.016 = 3.417, E 3.413. State moved to running.
In the rain arm the term's rain output now carries ~88% of the precipitation
and E is ~20% above plain slab SPEEDY (2.4-2.9 in the same months): the water
budget closes, but the term does much of SPEEDY's rain for it. The falsifier
reads total P; this is flagged for the analysis, not reinterpreted here.
Running (runs/manifest.jsonl): AIMIP r1/+2K/+4K on ds-serv8 for cz_s0 (the
runs started 12-06 23:00 as exploratory, same term and command, now recorded
as the cz_s0 runs), rain_s0 and cz_s7; column_zero seed-7 chain done 00:52;
rain seed-7 chain running on the laptop GPU, its AIMIP runs start when it ends.

## 2026-12-07T11:30  analyst
All twelve AIMIP runs done (r1/+2K/+4K for cz_s0, cz_s7, rain_s0, rain_s7, all
exit 0, runs/manifest.jsonl). Scored by tools/score_falsifier.py (new,
bias_correction/falsifier.py, tested) and tools/aimip_diagnostics.py; outputs
in WSL /root/jcm/aimip_diag_water (falsifier.csv, verdict.json, r1_cz, r1_rain,
warm_*). Plain slab numbers reproduce the 12-06 baseline (tas 2.63, ta500
1.53, hus700 1.10).

Discriminating diagnostic first, 1979-2014 global means, mm/day:

| run | P (SPEEDY + term rain) | E | P - E | add-back |
|---|---|---|---|---|
| plain slab | 2.787 | 2.788 | 0.000 | 0.002 |
| column_zero s0 | 2.470 | 2.449 | +0.022 | 0.022 |
| column_zero s7 | 2.638 | 2.630 | +0.009 | 0.010 |
| rain s0 | 0.430 + 3.004 = 3.434 | 3.415 | +0.018 | 0.021 |
| rain s7 | 0.261 + 3.174 = 3.435 | 3.424 | +0.011 | 0.012 |

The constraint holds: the November water sink (P 0.29 vs E 3.1-3.5) is gone,
P - E closes to 0.02 and the add-back stays under 0.05. The network still
tries to remove water (column_zero unconstrained source -2.1 / -2.6 mm/day);
the projection is what stops it. The rain arm runs a faster water cycle
(E +23% over plain) with the term making ~88-92% of the rain.

Headline metrics, cos-lat RMS of the 1979-2014 time-mean bias against ERA5
(K, g/kg; plain / cz s0 / cz s7 / rain s0 / rain s7):
tas annual 2.63 / 3.69 / 3.48 / 3.36 / 3.53; tas DJF 4.04 / 4.91 / 5.04 /
4.77 / 4.81; tas JJA 2.62 / 3.68 / 3.67 / 3.43 / 3.45; ta500 1.53 / 4.10 /
2.84 / 2.41 / 2.95; hus700 1.10 / 0.96 / 0.79 / 0.71 / 1.06.

Falsifier (preregistered, EXPERIMENT.md):
- column_zero: clause 1 FIRES (P at s0 is 88.6% of plain; s7 94.7%), clause 2
  holds (0.022, 0.010), clause 3 FIRES (beats plain beyond the seed spread at
  both seeds on 0 of 5; worse on all four T metrics, q700 better at s7 only).
- rain: clause 1 holds on total P (123%), clause 2 holds (0.021, 0.012),
  clause 3 FIRES (0 of 5; q700 better at s0 only).
Both arms are falsified. The terms are worse than plain slab SPEEDY on every
temperature metric, by more than any seed spread.

Secondary, not part of the falsifier:
- Uniform SST warming damps: global tas response +2K 1.53-1.87 K (plain 2.10),
  land 1.05-1.44 K (plain 2.08); +4K land 2.24-2.85 K (plain 4.29). A term
  trained on present-day ERA5 pulls the warm runs back toward the present.
- Land rain response: column_zero -4.6 to -9.5% at +2K (plain +6.2%). The rain
  arm's +33-35% counts SPEEDY pr only (sst_response does not add term_rain),
  so it is not comparable and is not quoted further.
- Land 2 m T trend 1979-2014: 0.09-0.12 K/decade (plain 0.13, ERA5 0.30).
- ENSO rain correlation, Nino 3.4 box: cz 0.58 / 0.47, rain 0.26 / 0.27
  (plain 0.52, ERA5 0.67).
State moved to analysis; the verdict (refuted, both arms) is the owner's to
confirm before writeup.

## 2026-12-08  owner
Verdict confirmed: refuted, both arms (clause 3 for both, clause 1 also for
column_zero). Checked before confirming: server and laptop term files are
identical (sha256), and every scored number reproduces from the raw netCDF in
an independent numpy script. Found on the way: run_aimip.py labelled hus in
kg kg-1 and zg in m2/s2 although it writes g/kg and m (fixed in 17d924e;
values were always right). State moved to writeup.

## 2026-12-10  analyst
Duncan (Slack, 2026-12-09): before a temperature-only term or a negative
result, rule out the land. The slab land still prescribes soil moisture
(soilw_am), so try SPEEDY with SLIM (a real water bucket), plain first, then
column_zero. /scr/johnsonkc201 now exists on ds-serv8.

SLIM ran only under the ECHAM physics in jax-gcm 3.1.0 (and on dev), with
surface data on T63 and finer. Ported on the jax-gcm branch speedy-slim
(21891be9, 9d99f103, local): land_model="slim" in SpeedySurfaceFlux, SLIM's
bucket and resistance set land evaporation, its soil column takes the skin
energy balance, precipitation split into snow below 273.15 K; T31 surface
data regridded from the mirror's T63 file (land means within 0.02%). Unit
tests close the land water and soil energy budgets to 1e-9 in float64; the
SPEEDY, surface and SLIM fast suites pass (634). This repo: --land-model slim
and --slim-file in every stage (bc34ac5), --evap-res-scale in run_aimip
(49ba7da), branch slim-land. Preregistration drafted in
decisions/2026-12-10-slim-land-preregistration.md (new folder recommended).

Gate run, plain SPEEDY+SLIM, AIMIP forcing 1978-10..1980-12 (laptop WSL, a
land check, not part of any claim), 1979-1980 vs plain slab r1:
- global P 2.653 E 2.653 (slab 2.795, 2.833) mm/day; bucket inside [0, 200],
  land mean 121 then 120 kg/m2; non-glacier snow near steady (March 37, 42
  kg/m2), glacier snow accumulates (207 to 491, no melt-out, as in SLIM).
- land is drier and warmer: land evaporation 1.12 vs 1.60 mm/day, land tas
  bias vs ERA5 +3.80 vs +2.04 K; tas annual RMS 3.40 vs 2.79 K, T500 1.53 vs
  1.53, q700 1.11 vs 1.08.
Reading: SPEEDY's land exchange coefficient (chl 1.2e-3, no roughness) gives
an aerodynamic resistance near 140 s/m against SLIM's CLM5 surface resistance
(land mean 530 s/m), so evaporation is a fraction of what SLIM sees under
ECHAM. Launched: plain SPEEDY+SLIM AIMIP r1/p2K/p4K on ds-serv8 with SLIM's
maps unchanged (outputs /scr/johnsonkc201/jcm31/out), and 2-year sensitivity
runs with evap_res_scale 0.5 and 0.25 on the laptop. The cache rebuild and
retrain wait until the land setting is agreed, since the cache is tied to it.
Sensitivity, same 2-year window: evap_res_scale 0.5 / 0.25 give land
evaporation 1.26 / 1.35 mm/day, land tas bias +3.42 / +3.10 K, tas annual
RMS 3.22 / 3.11 K (maps as is: 1.12, +3.80, 3.40; slab 1.60, +2.04, 2.79);
T500 and q700 barely move; budgets close (P - E 0.000). The resistance
explains part of the gap. The rest is likely the land temperature itself:
SPEEDY's slab relaxes it to the observed stl_am (tdland 40 days), SLIM's
column is free, so SPEEDY's warm land bias is no longer pulled back. Question
for Duncan before the cache is rebuilt: run the term on SLIM as is, or on a
SPEEDY-calibrated SLIM (evap_res_scale).

## 2026-12-10T19:00  analyst
Plain SPEEDY+SLIM AIMIP r1 and +2K done on ds-serv8 (exit 0, SLIM maps as
is; +4K still running). Diagnostics by tools/aimip_diagnostics.py and the new
tools/land_water.py, outputs in WSL /root/jcm/aimip_diag_slim (r1 vs plain
slab, warm vs plain SLIM, land_water.csv). A land check, not part of any claim.
Fix first: slab and SLIM runs differ by 7e-15 degrees in latitude, and xarray
silently dropped those rows when two runs were subtracted (the gate's land tas
bias used 4416 of 4608 cells). aimip_diagnostics now puts runs on one grid
(on_common_grid, tested). Corrected gate numbers, 1979-1980: land tas bias
+4.00 K for SLIM as is, +3.59 / +3.18 K at evap_res_scale 0.5 / 0.25, slab
+1.97 K.
1979-2014, plain slab vs plain SLIM:
- headline RMS: tas annual 2.63 / 3.22, DJF 4.04 / 4.67, JJA 2.62 / 3.21,
  ta500 1.53 / 1.50, hus700 1.10 / 1.11 (ta850 2.93 / 2.81, pr 1.75 / 1.69).
- global P = E 2.79 / 2.66 mm/day; land E 1.60 / 1.12 (grid box).
- SLIM land water: soil water 118 kg/m2, trend 0.04 kg/m2 per decade; runoff
  1.32 mm/day; land budget P - E_land - runoff - storage change closes to
  0.001 mm/day (with grid-box E it reads -0.07: a coastal cell's E includes
  its sea part). Glacier snow grows 85 kg/m2 per decade (0.023 mm/day over
  land); snow off glaciers steady at 23 kg/m2.
- land tas trend 1979-2014: 0.130 / 0.187 K/decade (ERA5 0.300).
- +2K: land tas +2.08 / +2.37 K, land rain +6.2 / +8.9%.
- ENSO box correlation 0.52 / 0.52 (ERA5 0.67).
Reading: the free land is warmer and drier in the mean but responds more to
forcing, closer to ERA5's trend. Update for Duncan built in
C:/JCM update for Duncan - 10 Dec (note, results.xlsx); the user sends it.
Cache rebuild still waits on his answer (SLIM as is or calibrated).
