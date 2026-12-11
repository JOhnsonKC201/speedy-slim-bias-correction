# 2026-12-04: preregistering the water-constrained retrain

Status: **adopted 2026-12-06 as option A** by the owner; the frontmatter
below is now in `EXPERIMENT.md` (state `smoke`), with the expected-effect
basis updated to the 2-year test-time run reported in LOG.md. Every number marked "exploratory" was found
before this draft was written and is a reason for the hypothesis, not evidence
for it.

## The decision

Duncan (email, 2026-12-03) asked for water conservation as a HARD constraint
on the term, the SPEEDY land model in the runs, and agreed to retraining on
1995-2014. Retraining on current physics is, per the 2026-11-16 Notes, "a
second claim and should be preregistered as such, not folded into" the
re-score. Two ways to record it:

| option | what changes |
| --- | --- |
| A. **Replace the draft hypothesis here** (recommended) | The re-score draft is retired with a LOG note: the 10-30 laptop re-score (exploratory) had the shipped term beating plain on 3/5 (seed 0) and 2/5 (seed 7), and the 11-19 AIMIP runs showed both terms are a water sink, so nobody intends to pursue "no retraining". This folder carries the retrain claim below. |
| B. New folder `experiments/nn-bias-correction-water/` | Keeps the re-score open here as its own claim. Costs a second roster entry and splits one code base across two records. |

Default if unanswered: A.

## Proposed frontmatter (option A)

```yaml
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
    physics. Exploratory, 2026-12-04: the November AIMIP term with the
    constraint applied at test time (no retrain) restored global P from 0.55
    to 2.90 mm/day over days 11-20 of a cold-start run, with a 0.033 mm/day
    positivity add-back; the 2-year test-time AIMIP run will be reported in
    LOG.md before any retrain is submitted.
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
                  # precipitation output: owner to confirm with Yilun.
compute:
  machine: devbox          # pending: account on ds-serv8 to be restored
  budget_gpu_hours: 60     # estimate: cache rebuild once + 2 arms x 2 seeds x stages 1-4
  per_run_cap_gpu_hours: 12
  spent_gpu_hours: 0
smoke:
  config: >
    tools/train_offline_multiyear.py --years 2003-2004 --val-years 2010
    --steps 300 --frame-stride 8 --max-year 2014 --water-constraint column_zero
    on the slab-land cache, then tools/run_aimip.py --land-model slab for one
    month with the resulting term.
  criteria:
    - fast test suite green on jax-gcm 3.1.0
    - stage 1 finishes finite with held-out MSE ratio below 1.0 (better than the no-op)
    - the one-month AIMIP run is finite and its global cap_water_flux is below 0.05 mm/day
```

## Disclosures the owner should keep

- The smoke command above was already run once on 2026-12-04, on the OLD
  (prescribed-land) cache, while debugging: held-out ratio 0.672 with the
  constraint, 0.626 without. Its criteria are set after that run, so the
  formal smoke must be the rerun on the slab-land cache.
- The variance-weighted spread of the correction (`water_spread`, dsigma times
  the squared per-level output scale) was chosen after a uniform shift
  failed that same smoke run (ratio 7.3). The choice is a design fix, made
  before any skill metric was looked at.
- The `rain` arm's design, fixed in code before any run used it: one extra
  network output r, rain P = (1 mm/day) * softplus(r - 3), so P >= 0 and a
  fresh term rains about 0.05 mm/day; the column loses exactly P with the
  same per-level spread as column_zero; the condensation heat L*P goes into
  temperature at the levels the water left (energy closes too), whatever
  `correct` says; the term's rain is reported as `term_rain` and counted in
  the budget's P - E (SPEEDY's own `pr` does not include it). The offline
  warm start uses unit surface pressure for the rain-to-humidity conversion
  (the offline rows carry none); the online stage runs the real model.
- The existing ERA5 cache was nudged on prescribed land and is now refused by
  slab training (`era5_cache.LEGACY_LAND_MODEL`); it has to be rebuilt on
  jax-gcm 3.1 before stage 1 is meaningful.
