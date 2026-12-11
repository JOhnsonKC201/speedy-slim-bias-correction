---
id: nn-bias-correction
title: Online-trained NN bias-correction term for SPEEDY
kind: experiment
owner: johnson
issue: null
created: 2026-09-09
updated: 2026-12-08
retrofitted: false

artifacts:
  - terms/

state: writeup
next_action: >
  Verdict refuted, both arms (owner confirmed 2026-12-08, LOG.md). Update for
  Duncan built in C:/JCM update for Duncan - 8 Dec (email.txt,
  progress_note.pdf, results.xlsx); the owner sends it. Lab PR only after
  Duncan has seen it.
  Need /scr/johnsonkc201 (request drafted for Duncan): the shared root disk of ds-serv8 is full.
wake_after: null

# Adopted 2026-12-06 (option A of decisions/2026-12-04-water-constraint-preregistration.md):
# the November re-score draft ("no retraining") is retired, see LOG.md.
hypothesis: >
  A bias-correction term whose humidity tendency conserves column water by
  construction (water_constraint column_zero: the term may move water between
  levels, never add or remove it), trained through that constraint on SPEEDY
  with its prognostic slab land (jax-gcm 3.1; train 1995-2009, select
  2010-2014, AIMIP-compliant), keeps the model's water cycle in an AIMIP free
  run and still corrects its mean state: over 1979-2014 the global-mean
  precipitation stays within 10% of plain slab-land SPEEDY's and the term
  beats plain slab-land SPEEDY on at least 3 of the 5 headline metrics by more
  than the seed spread. A second arm, water_constraint rain (an ACnet-style
  non-negative rain output that closes the column budget exactly, with the
  matching latent heating), is scored the same way; column_zero is primary.
discriminating_diagnostic: >
  AIMIP 1979-2014 global-mean (cos-lat) precipitation pr and evaporation
  evspsbl for plain slab-land SPEEDY and each trained term, from
  bias_correction.water_budget (aimip_diagnostics.py writes water_budget.csv),
  together with the time-mean cap_water_flux (water jax-gcm's positivity cap
  adds back). Computed before any skill metric.
expected_effect:
  quantity: global-mean precipitation, constrained term minus plain slab SPEEDY, 1979-2014
  magnitude: within 10% of plain (plain was 2.77 mm/day on prescribed land, 1979-1980)
  units: mm/day
  basis: >
    By construction the term's own column water change is zero, so P - E can
    only be moved by the term through its effect on E and on the rest of the
    physics. Exploratory, 2026-12-04 (LOG.md): the November AIMIP term with
    the constraint applied at test time, no retrain, on slab land, 1979-1980:
    global P 2.59, E 2.56, P - E +0.03 mm/day, positivity add-back 0.019
    (unconstrained: P 0.29, E 3.50), but the mean state drifted (T500 +3.70 K,
    q700 +1.60 g/kg), which is why the claim is about a term trained through
    the constraint.
noise_floor:
  quantity: headline-metric difference between seeds 0 and 7 of the same recipe
  estimate: up to 0.89 K (near-surface T, July 2026 reseeds); T500 2.69 vs 4.01 K on the 10-30 dev re-score
  units: K (T metrics), g/kg (q700)
  source: docs/method-and-results.md reseed table; LOG.md 2026-10-30 re-score (exploratory)
  ensemble_needed: 2 seeds (0 and 7) per arm
falsifier: >
  Any of: (1) a constrained term's 1979-2014 global P is below 90% of plain
  slab-land SPEEDY's at either seed; (2) its time-mean cap_water_flux exceeds
  0.05 mm/day globally (the constraint leaks through the positivity cap);
  (3) it beats plain slab-land SPEEDY on fewer than 3 of the 5 headline
  metrics by more than the seed spread at both seeds. Headline metrics:
  cos-lat RMS against ERA5 monthly means over 1979-2014 of near-surface air
  temperature (annual, DJF, JJA), T500 and q700.

prior_work:
  - ref: arXiv:1909.00912
    delta: >
      Beucler et al. hard-constrain an offline emulator of SPCAM by solving
      one output level as the residual; here the constraint sits on an
      online-trained bias-correction term inside a running GCM, as a
      variance-weighted projection (no single level absorbs the residual).
  - ref: doi:10.1017/eds.2022.22
    delta: >
      Harder et al. apply completion and correction layers to an aerosol
      microphysics emulator; here the same idea closes the water budget of a
      learned tendency trained by backpropagating through SPEEDY rollouts.
adjacency:
  checked: 2026-12-04
  conflicts: []   # nn-cloud-emulator shares keywords (precipitation, online
                  # training); this term is a correction, not a cloud or
                  # convection surrogate. The rain arm adds a learned
                  # precipitation output: to confirm with Yilun.

compute:
  machine: devbox          # ds-serv8 for the AIMIP runs (CPU, 12 runs, 0 GPU hours). Training runs on the owner's
                           # laptop GPU (RTX 5060): the 21 GB cache cannot be moved over its link.
  budget_gpu_hours: 60     # estimate: cache rebuild once + 2 arms x 2 seeds x stages 1-4
  per_run_cap_gpu_hours: 12
  spent_gpu_hours: 5.7    # laptop GPU, smoke v2 chains + seed-7 chains (runs/manifest.jsonl)

smoke:
  config: configs/smoke-water-constraint-v3.yaml   # v1, v2 failed (LOG.md); full seed-0 chain, six-month check
  criteria:
    - fast test suite green on jax-gcm 3.1.0
    - stage 1 finishes finite with held-out MSE ratio below 1.0 (better than the no-op)
    - the six-month AIMIP run (1979-01..06) is finite and its Feb-Jun global cap_water_flux is below 0.05 mm/day (v3)
  passed: true
  record: nnbc-smoke-v3-column_zero-s0   # primary arm; rain arm: nnbc-smoke-v3-rain-s0, also passed

blocked_on:
  question: null
  options: []
  recommendation: null
  default_action: null
  deadline: null

verdict: refuted
verdict_basis: >
  AIMIP 1979-2014, seeds 0 and 7 (LOG.md 2026-12-07T11:30, scored by
  tools/score_falsifier.py and rechecked independently). The water constraint
  holds in both arms (global P - E +0.01 to +0.02 mm/day, add-back 0.010 to
  0.022), but clause 3 fires for both: neither arm beats plain slab-land
  SPEEDY beyond the seed spread on any temperature metric (tas annual 2.63 K
  plain vs 3.36 to 3.69 K, T500 1.53 vs 2.41 to 4.10 K); q700 improves at one
  seed per arm only. Clause 1 also fires for column_zero (seed 0 P is 88.6%
  of plain).
kill_reason: null
---

# Online-trained NN bias-correction term for SPEEDY

## Question

Can a per-column MLP, trained online by backpropagating through model
rollouts against ERA5 and run as an ordinary `PhysicsTerm`, remove part of
SPEEDY's systematic error from inside the running simulation — with ERA5 as a
training signal only, so the free-running corrected model needs no reanalysis
input at run time?

## Findings and design

This folder predates the preregistration schema; the work up to 2026-09-19
was recorded, not preregistered. The method, the held-out results, the seed-spread
caveats and the twelve rejected configurations are in
[`docs/method-and-results.md`](docs/method-and-results.md), which is the
source of truth. [`terms/TERMS_README.md`](terms/TERMS_README.md) indexes and
scores every trained term — the terms in `terms/` are the deliverable and are
declared under `artifacts:` in the frontmatter. The library and its tests are
in `bias_correction/`, one driver per training stage in `tools/`, the sweeps
and probes behind the rejected results in `experiments/` (shell campaigns
under `experiments/campaigns/`), and the training walkthroughs in
`notebooks/`. Proposed for the model repository as jax-gcm PR #764 and moved
here; only the two API changes it needed went upstream (jax-gcm #767).

## Record to 2026-09-19 (pre-schema phase)

Carried as `verdict: supported` while this entry was `retrofitted: true` and
`done`. Moved here when the experiment was reopened on 2026-11-16, because
the frontmatter verdict now belongs to the reopened question:

> Free-running with the shipped 148k-parameter insolation term, cos-latitude
> weighted RMS against ERA5 over 2016-2022 (seven held-out years) beats plain
> SPEEDY on all five headline metrics at both trained seeds — e.g.
> near-surface T 3.64 to 3.29 K annual, T at 500 hPa 4.73 to 2.53 K, humidity
> 1.46 to 0.79 g/kg at seed 0 — an improvement far larger than the seed
> spread measured on reseeded variants (up to 0.89 K surface). All scores are
> against SPEEDY physics as of jax-gcm 748413a (July 2026); the re-score
> against current dev is the flagged follow-up (docs/method-and-results.md,
> terms/TERMS_README.md).

## Notes

**Reopened 2026-11-16 (Duncan: not done).** What is outstanding is the
re-score. Every score was produced on the SPEEDY physics as of jax-gcm
`748413a` (July 2026); the surface flux and vertical diffusion schemes changed
on `dev` afterwards, and the term has not been re-scored against current
plain SPEEDY. The two known training-data alignment fixes are intended to
land with it (the leap-day timestamp shift in `era5_data.py`, the fixed 2001
`start_date` in `train_online_multiyear.py`). Per CLAUDE.md the entry is now
`retrofitted: false` at `scoping`; the hypothesis in the frontmatter is a
draft for Johnson to confirm, and nothing else of the preregistration is
written. The re-score needs GPU time, so it needs a machine, a budget and a
smoke run under the schema before anything is submitted. If the term has to
be retrained on current physics, that is a second claim and should be
preregistered as such, not folded into this one.

`roster.yaml` carries this work as `nn-bias-correction` (Johnson); adjacent
NN-in-the-loop efforts (`nn-cloud-emulator`, Yilun) should check both entries
before starting.
