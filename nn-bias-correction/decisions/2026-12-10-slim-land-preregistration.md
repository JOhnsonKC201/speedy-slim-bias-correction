# 2026-12-10: preregistering the column_zero term on the SLIM land

Status: **draft**, written before any SPEEDY+SLIM run of the term. The only
SPEEDY+SLIM numbers that exist when this is written are from the plain gate
run (1978-10 to 1980-12, see LOG.md); they are a check that the land works,
not evidence for the hypothesis.

## Why

The 2026-12-07 verdict refuted both water-constrained arms on slab-land
SPEEDY: the water budget closed, but neither term beat plain SPEEDY on any
temperature metric beyond the seed spread. Duncan (Slack, 2026-12-09) asked to
rule out the land before choosing between a temperature-only term and a
negative-result write-up: SPEEDY's slab land still prescribes soil moisture
(`soilw_am`), so the November term's drying may have been compensating for a
land that cannot dry or wet. SLIM, ported to SPEEDY on the jax-gcm branch
`speedy-slim` (2026-12-10), has a soil-water bucket, a snow bucket and a
ten-layer soil temperature column instead.

## Where it is recorded

The refuted claim is finished; this is a new one. The lab ladder has no way
back from `writeup`, and a new claim enters at `scoping`, so:

| option | what changes |
| --- | --- |
| A. **New folder `experiments/nn-bias-correction-slim/`** (recommended) | Own frontmatter and manifest, roster entry, code by path from `nn-bias-correction/` (no copy). The refuted folder stays in `writeup` until its `draft.md`. |
| B. Reuse this folder | Would mean rewriting a recorded verdict, which the lab rules do not allow. |

Default if unanswered: A.

## Proposed frontmatter

```yaml
hypothesis: >
  On SPEEDY with the SLIM land (prognostic soil water, snow and soil
  temperature; jax-gcm branch speedy-slim), a bias-correction term with the
  column_zero hard water constraint, trained through it on SPEEDY+SLIM
  (train 1995-2009, select 2010-2014, AIMIP-compliant, same recipe as the
  2026-12-06 retrain), beats plain SPEEDY+SLIM in an AIMIP free run: over
  1979-2014 its global-mean precipitation stays within 10% of plain
  SPEEDY+SLIM's and it beats plain SPEEDY+SLIM on at least 3 of the 5
  headline metrics by more than the seed spread.
discriminating_diagnostic: >
  AIMIP 1979-2014 global-mean (cos-lat) pr and evspsbl, and the land-mean
  SLIM bucket (mrsob), for plain SPEEDY+SLIM and each trained term, plus the
  time-mean cap_water_flux; computed before any skill metric.
expected_effect:
  quantity: headline wins over plain SPEEDY+SLIM beyond the seed spread, 1979-2014
  magnitude: at least 3 of 5 at both seeds
  units: count of metrics
  basis: >
    Duncan's hypothesis (2026-12-09): with soil moisture prescribed, the
    land could not answer the term's change to the near-surface humidity and
    temperature, so the term's correction fought the land. On slab land the
    constrained terms lost on every temperature metric (2026-12-07). If the
    prescribed soil moisture was the cause, an interactive bucket should let
    the same recipe win where it lost.
noise_floor:
  quantity: headline-metric difference between seeds 0 and 7 of the same recipe
  estimate: up to 1.26 K (T500, column_zero on slab land, 2026-12-07)
  units: K (T metrics), g/kg (q700)
  source: LOG.md 2026-12-07T11:30 (falsifier.csv)
  ensemble_needed: 2 seeds (0 and 7)
falsifier: >
  Any of: (1) the term's 1979-2014 global P is below 90% of plain
  SPEEDY+SLIM's at either seed; (2) its time-mean cap_water_flux exceeds
  0.05 mm/day globally; (3) it beats plain SPEEDY+SLIM on fewer than 3 of
  the 5 headline metrics by more than the seed spread at both seeds.
  Headline metrics: cos-lat RMS against ERA5 monthly means over 1979-2014 of
  near-surface air temperature (annual, DJF, JJA), T500 and q700. Scored by
  tools/score_falsifier.py with --plain the plain SPEEDY+SLIM run.
prior_work:
  - ref: doi:10.1175/JCLI-D-18-0812.1
    delta: >
      Lague et al. (2019, J. Climate 32, 5725-5744) built SLIM to separate land-surface properties from their
      climate effects in CESM; here SLIM is the land under SPEEDY, and the
      question is whether a learned atmospheric correction still helps once
      soil moisture is interactive.
  - ref: arXiv:1909.00912
    delta: >
      Beucler et al. hard-constrain an offline emulator; here the constraint
      sits on an online-trained correction inside a running GCM, now with an
      interactive land water store on the other side of the surface flux.
adjacency:
  checked: 2026-12-10
  conflicts: []
compute:
  machine: devbox   # training on the owner's laptop GPU; AIMIP runs on ds-serv8 (CPU)
  budget_gpu_hours: 20   # cache rebuild + column_zero x 2 seeds x stages 1-4
  per_run_cap_gpu_hours: 8
smoke:
  config: configs/smoke-slim-cz.yaml   # full seed-0 chain, then a six-month AIMIP check
  criteria:
    - jax-gcm speedy-slim and experiment fast suites green
    - plain SPEEDY+SLIM gate run (1978-10..1980-12) finite, buckets inside [0, capacity], global P - E below 0.05 mm/day
    - stage 1 finishes finite with held-out MSE ratio below 1.0
    - the six-month AIMIP run (1979-01..06) is finite with Feb-Jun global cap_water_flux below 0.05 mm/day
```

Only column_zero: Duncan named it, and the rain arm was the worse of the two
on slab land (ENSO correlation 0.26 against plain's 0.52).

Also reported, descriptively (not part of the claim): plain SPEEDY+SLIM
against plain slab-land SPEEDY on the same headline metrics, land trend,
+2K/+4K land warming and land precipitation response.
