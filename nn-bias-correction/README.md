# nn-bias-correction

A small neural network that runs as an ordinary `PhysicsTerm` on top of SPEEDY
and removes part of the model's systematic error from inside the running
simulation, rather than post-processing the output. It reads the model's own
column state and needs no reanalysis at run time.

This is the one-column scheme from jax-gcm issue #356. It was first proposed
for the model repository as [jax-gcm
PR #764](https://github.com/climate-analytics-lab/jax-gcm/pull/764), which was
closed: the experiment belongs here, and only the two API changes it needed
went upstream (see [Dependencies](#dependencies)).

**Start with [`docs/method-and-results.md`](docs/method-and-results.md)** — the
architecture, the four training stages, the held-out results, a table of twelve
things that were tried and rejected, and the limitations. That page is the
source of truth; this README is the summary and the map.

## The result

Trained on 1995-2015 and scored on 2016-2022, seven years absent from training,
free-running with no nudging and no reanalysis input. Cos-latitude weighted RMS
against ERA5, with plain SPEEDY over the same period in the first column.

| Metric | plain SPEEDY | with the term, seed 0 | same recipe, seed 7 |
|---|---|---|---|
| Near-surface T, annual | 3.64 K | 3.29 K | 3.23 K |
| Near-surface T, DJF | 3.60 K | 3.32 K | 3.38 K |
| Near-surface T, JJA | 4.17 K | 3.87 K | 3.85 K |
| T at 500 hPa | 4.73 K | 2.53 K | 3.70 K |
| Specific humidity | 1.46 g/kg | 0.79 g/kg | 1.00 g/kg |

Three things to know before reading that as a headline:

1. **These are single training runs.** The shipped recipe reproduced 5 of 5 at a
   second seed, but the same architecture without the context input, reseeded
   three times, gave 5, 3 and 5 metrics improved, with spreads up to 0.89 K at
   the surface and 2.79 K at 500 hPa. The improvement over plain SPEEDY is far
   larger than that spread and is not in question; a ranking of one corrected
   term against another on a 7-year window is not supported.
2. **The scores predate the current SPEEDY physics.** Every number was produced
   on jax-gcm commit `748413a` (July 2026). The surface flux and vertical
   diffusion schemes changed on `dev` afterwards. The term still loads,
   composes and runs against current `dev`, but it has not been re-scored
   against the current plain SPEEDY. That re-score is the next thing to do here.
3. **What fixed winter was capacity, not the context feature.** At 8,352
   parameters no configuration beat plain SPEEDY in DJF, whether it was given a
   land mask, a seasonal input, or twenty-one years of data instead of one. At
   148k parameters every configuration did, with or without a context input.
   The insolation term ships because it is the only one that scored 5 of 5 in
   two seeds and on both the in-sample and the held-out years.

## Layout

```
bias_correction/   the library: the PhysicsTerm, the network, the four training
                   stages, the ERA5 loader and cache, the pinned eval protocol.
                   Tests are co-located as *_test.py.
tools/             the drivers that produce and score a term, one per stage,
                   plus the scoring tables. See tools/README.md.
experiments/       the sweeps, probes and figure scripts behind the rejected
                   results. experiments/campaigns/ holds the shell drivers.
terms/             every trained term (.npz), with TERMS_README.md as the index
                   and scorecard. The reference term is
                   online_term_t31_big_insol_vt.npz.
notebooks/         the two exploratory notebooks, offline and online training.
docs/              the method write-up.
_paths.py          project-root resolution, shared by every driver.
```

## Running a trained term

```python
from jcm.model import Model
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics
from bias_correction import load_bias_correction

coords = get_speedy_coords(layers=8, spectral_truncation=31)
term = load_bias_correction("terms/online_term_t31_big_insol_vt.npz")
model = Model(coords=coords, terrain=terrain,
              physics=speedy_physics() + term)
```

`requires` and `provides` are empty, so the term composes anywhere in the
stack; append it last. A freshly built term (`make_bias_correction(coords)`) is
a zero-initialised no-op, so composing it changes nothing until it is trained.

## Dependencies

`jcm` is an ordinary installed dependency here, not a sibling checkout:

```bash
pip install -e /path/to/jax-gcm     # brings in jax, flax, dinosaur, ...
```

Nothing in this project is installed, so the drivers put the project root on
`sys.path` themselves through `_paths.py`. Set `BC_ROOT` to point them at a
different checkout.

**Running a trained term works against jax-gcm `dev` as it stands.** *Training*
a new one additionally needs two API changes that were split out of PR #764 and
sent upstream separately: optional specific-humidity relaxation in
`jcm.nudging` (which is how the training cache is built) and the public
`vertical_interp_log_p` in `jcm.data.bc.interpolate_ozone` (which the ERA5
loader reuses). Until those merge, build the cache against a jax-gcm checkout
that carries them.

One test imports `jcm.dycore._fake_cubed_sphere.FakeCubedSphereDycore`, a
private test double with no API guarantee. It works against a source checkout
and can break without notice.

## Tests

```bash
pytest -m "not slow"     # 213 tests, no GPU, about a minute
pytest -m slow           # composes the shipped term onto SPEEDY and runs it
```

`pyproject.toml` here is not a package definition — it carries the pytest
settings (tests are `*_test.py`, which is not pytest's default, so without it
nothing is collected) and the ruff configuration this code was written against.
