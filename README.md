# SPEEDY NN bias correction: water constraint and SLIM land

Working snapshot of my bias-correction work on SPEEDY (jax-gcm), supervised by
Dr. Duncan Watson-Parris. It collects everything needed to pick the work up
again: the experiment code, the jax-gcm changes, the run scripts, and the
updates sent so far.

Snapshot date: 2026-12-10.

## Layout

| Folder | What it holds |
|---|---|
| `nn-bias-correction/` | The experiment: training, AIMIP runs, diagnostics, tests, `EXPERIMENT.md`, `LOG.md`, preregistrations in `decisions/`, trained terms in `terms/` |
| `jax-gcm-speedy-slim/` | Two patches on jax-gcm tag `3.1.0` that couple the SLIM land model to SPEEDY (`land_model="slim"`) and regrid SLIM's surface maps to T31 |
| `scripts/` | Server launch script for the plain SPEEDY+SLIM AIMIP runs, its setup script, and the local diagnostics script |
| `deliverables/` | The 8 Dec and 10 Dec updates for Duncan: message text, PDF note, workbook, and the build that regenerates them from CSVs |

## Where things stand

1. **Water constraint (done, refuted).** The November term was a water sink:
   it removed almost the whole hydrological cycle. Two hard constraints were
   built (`column_zero`, a mass-weighted projection, and `rain`, a rain head
   with latent heating). Both close the water budget (P minus E within
   0.02 mm/day), but both are worse than plain SPEEDY on every temperature
   score. The preregistered verdict is refuted. See `deliverables/2026-12-08`.
2. **SLIM land (in progress).** Duncan asked to rule out the land first,
   because SPEEDY's slab land still prescribes soil moisture. SLIM (a real
   water bucket) was only wired into the ECHAM physics, so it was ported to
   SPEEDY. Plain SPEEDY+SLIM AIMIP r1 and +2K are done:
   - soil water holds at about 118 kg/m2 with no drift;
   - the land is drier and warmer than with the slab (land E 1.12 vs
     1.60 mm/day, tas RMSE 3.22 vs 2.63 K);
   - the land responds more (trend 0.187 vs 0.130 K/decade, ERA5 0.300;
     +2.37 vs +2.08 K under +2K).
   See `deliverables/2026-12-10`.

## Next steps

1. When the +4K run finishes, rerun `scripts/diag_slim.sh p4k` and
   `deliverables/2026-12-10/build/refresh.sh`. The note adds the +4K sentence
   by itself once those numbers exist.
2. Wait for Duncan's answer: train on SLIM as is, or calibrate SLIM's
   evaporative resistance for SPEEDY first (a 0.25 scale brings the land
   bias from +4.0 to +3.2 K in a 2-year test).
3. Then follow `nn-bias-correction/decisions/2026-12-10-slim-land-preregistration.md`:
   adopt it, build the SLIM nudged cache for 1995-2014, run the smoke test,
   retrain `column_zero` at seeds 0 and 7, run AIMIP r1/+2K/+4K, and score
   against plain SPEEDY+SLIM with `tools/score_falsifier.py`.

## Restoring the code

```bash
# jax-gcm with the SLIM coupling
git clone https://github.com/climate-analytics-lab/jax-gcm.git
cd jax-gcm
git checkout -b speedy-slim 3.1.0
git am ../jax-gcm-speedy-slim/*.patch

# experiments: run from nn-bias-correction with that jax-gcm on the path
cd ../nn-bias-correction
PYTHONPATH=../jax-gcm python -m pytest -q tools/ bias_correction/
```

JAX does not run natively on my Windows laptop, so everything runs in WSL
(Python 3.13) or on the lab server's CPUs. The T31 SLIM file is made by
`jcm/data/mirror/make_slim_gaussian.py` from the patched jax-gcm.

## Notes

- Every number in the PDF notes comes from the CSVs in each `build/data`
  folder; `refresh.sh` rebuilds the note and workbook from them.
- `nn-bias-correction/` is a copy of the folder from the lab's
  `jcm-experiments` repository (branch `slim-land`); its history lives there.
