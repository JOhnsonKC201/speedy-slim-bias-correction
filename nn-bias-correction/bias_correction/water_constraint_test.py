"""Hard water-conservation constraint on the term's humidity tendency.

Duncan Watson-Parris, 2026-12-03: the November AIMIP runs showed the term
removing about 2.5 mm/day of water vapour directly, so rain nearly stopped.
He asked for water conservation as a HARD constraint (Beucler et al. 2021,
arXiv 1909.00912; Harder et al. 2022, doi 10.1017/eds.2022.22) rather than a
loss penalty. ``column_zero`` makes the column-integrated humidity tendency of
the term exactly zero: the term may move water between levels, never create
or delete it.
"""
import os
import tempfile
import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics_interface import PhysicsState

from bias_correction.nn_bias_correction import (
    FIELD_ORDER,
    RAIN_HEAD_OFFSET,
    DenseWeights,
    NNBiasCorrection,
    TERM_Q_PER_STATE_Q,
    WATER_CONSTRAINTS,
    init_mlp,
    make_bias_correction,
    mlp,
    project_column_zero,
    water_spread,
)
import jcm.constants as jc
from bias_correction.offline_training import (
    compute_norm_stats,
    constrain_normalized_output,
    corrected_feature_mask,
    norm_stats_dataset,
    normalized_mse,
    train,
)

NLEV = 8
_CORRECT = ("temperature", "specific_humidity")


def _speedy_dsigma():
    """SPEEDY's 8 layer thicknesses (unequal: 0.05 at the top, 0.12 lower down)."""
    boundaries = np.asarray(get_speedy_coords(layers=NLEV).vertical.boundaries)
    return jnp.asarray(np.diff(boundaries))


def _coords():
    return SimpleNamespace(nodal_shape=(NLEV,),
                           vertical=get_speedy_coords(layers=NLEV).vertical,
                           horizontal=SimpleNamespace(
                               latitudes=jnp.deg2rad(jnp.array([-40.0, 0.0, 40.0]))))


def _state(key):
    shape = (NLEV, 4, 3)
    k = jax.random.split(key, 5)
    return PhysicsState(
        u_wind=jax.random.normal(k[0], shape),
        v_wind=jax.random.normal(k[1], shape),
        temperature=250.0 + jax.random.normal(k[2], shape),
        # kg/kg at the model boundary, as jax-gcm carries it
        specific_humidity=1e-3 * (1.0 + jax.random.uniform(k[3], shape)),
        geopotential=jnp.zeros(shape),
        # unequal surface pressure: the constraint must not depend on it
        normalized_surface_pressure=0.7 + 0.3 * jax.random.uniform(k[4], shape[1:]),
        tracers={},
    )


def _column_water(dq, dsigma):
    """sum_k dsigma_k dq_k per column, for a (nlev, *horiz) field."""
    return jnp.tensordot(dsigma, dq, axes=(0, 0))


class TestProjectColumnZero(unittest.TestCase):
    def setUp(self):
        self.w = _speedy_dsigma()
        self.dq = jax.random.normal(jax.random.key(0), (5, NLEV))   # (ncols, nlev)

    def test_removes_the_column_water_change(self):
        out = project_column_zero(self.dq, self.w)
        self.assertEqual(out.shape, self.dq.shape)
        residual = np.abs(np.asarray(out @ self.w))
        scale = np.asarray(jnp.abs(self.dq) @ self.w)
        self.assertTrue(np.all(residual <= 1e-6 * scale), residual / scale)

    def test_leaves_a_conserving_tendency_unchanged(self):
        conserving = project_column_zero(self.dq, self.w)
        again = project_column_zero(conserving, self.w)
        np.testing.assert_allclose(np.asarray(again), np.asarray(conserving),
                                   atol=1e-6)

    def test_correction_is_uniform_in_the_vertical(self):
        # The smallest change in the mass-weighted norm that conserves water
        # shifts every level of a column by the same amount (no single level
        # absorbs the whole residual, unlike ACnet's completion).
        shift = np.asarray(project_column_zero(self.dq, self.w) - self.dq)
        np.testing.assert_allclose(shift, shift[:, :1] * np.ones((1, NLEV)),
                                   atol=1e-6)

    def test_differentiable(self):
        g = jax.grad(lambda d: jnp.sum(project_column_zero(d, self.w) ** 2))(self.dq)
        self.assertTrue(bool(jnp.all(jnp.isfinite(g))))

    def test_correction_follows_the_spread(self):
        spread = jnp.array([1e-6, 1e-4, 1e-2, 0.1, 0.5, 1.0, 1.0, 1.0])
        out = project_column_zero(self.dq, self.w, spread)
        residual = np.abs(np.asarray(out @ self.w))
        self.assertTrue(np.all(residual <= 1e-6 * np.asarray(jnp.abs(self.dq) @ self.w)))
        # shift = -c * spread; read c off the bottom level (spread 1) and
        # compare in absolute terms: at spread 1e-6 the float32 difference
        # out - dq has no relative precision left.
        shift = np.asarray(out - self.dq)
        c = shift[:, -1:] / float(spread[-1])
        np.testing.assert_allclose(shift, c * np.asarray(spread)[None, :],
                                   atol=1e-6 * float(jnp.max(jnp.abs(self.dq))))


class TestTermWaterConstraint(unittest.TestCase):
    def setUp(self):
        self.state = _state(jax.random.key(1))
        self.dsigma = _speedy_dsigma()
        kw = dict(nlev=NLEV, hidden=(16, 16), key=jax.random.key(2),
                  zero_last_layer=False, out_scale_per_day=1.0)
        self.free = make_bias_correction(**kw)
        self.free.cache_coords(_coords())
        self.held = make_bias_correction(**kw, water_constraint="column_zero")
        self.held.cache_coords(_coords())

    def _tend(self, term):
        tend, diags = term(self.state, {}, forcing=None, terrain=None)
        return tend, diags

    def test_unconstrained_term_changes_column_water(self):
        tend, _ = self._tend(self.free)
        self.assertGreater(float(jnp.max(jnp.abs(
            _column_water(tend.specific_humidity, self.dsigma)))), 0.0)

    def test_constrained_term_conserves_column_water(self):
        tend, _ = self._tend(self.held)
        water = np.abs(np.asarray(_column_water(tend.specific_humidity, self.dsigma)))
        scale = np.asarray(_column_water(jnp.abs(tend.specific_humidity), self.dsigma))
        self.assertTrue(np.all(water <= 1e-6 * scale + 1e-30), water)

    def test_temperature_is_untouched_by_the_water_constraint(self):
        free, _ = self._tend(self.free)
        held, _ = self._tend(self.held)
        np.testing.assert_array_equal(np.asarray(held.temperature),
                                      np.asarray(free.temperature))

    def test_reports_the_water_flux_it_would_have_removed(self):
        # The diagnostic is the UNconstrained term's column water change in
        # kg m-2 s-1, so a run can show how much the constraint is holding back.
        _, diags = self._tend(self.held)
        flux = diags["bias_term_water_flux"]
        self.assertEqual(flux.shape, (4, 3))
        free, _ = self._tend(self.free)
        psa = self.state.normalized_surface_pressure
        expect = (_column_water(free.specific_humidity, self.dsigma)
                  * psa * 1.0e5 / 9.81)
        np.testing.assert_allclose(np.asarray(flux), np.asarray(expect),
                                   rtol=1e-3)

    def test_dry_levels_take_almost_none_of_the_correction(self):
        # SPEEDY's q-tendency scale falls ~2000x to the top level; a uniform
        # shift there would be tens of sigma. The term spreads the correction
        # by dsigma * s_q**2 instead.
        iq = FIELD_ORDER.index("specific_humidity")
        s_q = jnp.array([1.5e-8, 2.5e-7, 1.7e-6, 5.7e-6, 1.4e-5, 2.4e-5, 2.8e-5, 2.9e-5])
        out_scale = self.held.out_scale.get_value().at[
            iq * NLEV:(iq + 1) * NLEV].set(s_q)
        held = self.held.rebuild(self.held.weights.get_value(), out_scale=out_scale)
        free = self.free.rebuild(self.free.weights.get_value(), out_scale=out_scale)
        held.cache_coords(_coords())
        free.cache_coords(_coords())
        shift = (self._tend(held)[0].specific_humidity
                 - self._tend(free)[0].specific_humidity)          # (nlev, 4, 3)
        spread = np.asarray(water_spread(out_scale, self.dsigma))[:, None, None]
        c = np.asarray(shift)[-1:] / spread[-1:]          # bottom level, best conditioned
        free_q = np.abs(np.asarray(self._tend(free)[0].specific_humidity))
        np.testing.assert_allclose(np.asarray(shift), c * spread,
                                   atol=1e-5 * float(free_q.max()))
        # the top level takes a vanishing share of the correction
        self.assertLess(float(np.max(np.abs(np.asarray(shift)[0]))),
                        1e-4 * float(np.max(np.abs(np.asarray(shift)[-1]))))
        held_q = self._tend(held)[0].specific_humidity
        water = np.abs(np.asarray(_column_water(held_q, self.dsigma)))
        scale = np.asarray(_column_water(jnp.abs(held_q), self.dsigma))
        self.assertTrue(np.all(water <= 1e-6 * scale + 1e-30), water / scale)

    def test_needs_cache_coords_rather_than_running_unconstrained(self):
        term = make_bias_correction(nlev=NLEV, hidden=(16, 16),
                                    water_constraint="column_zero")
        with self.assertRaisesRegex(RuntimeError, "cache_coords"):
            term(self.state, {}, forcing=None, terrain=None)

    def test_unknown_constraint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "water_constraint"):
            make_bias_correction(nlev=NLEV, water_constraint="loss")

    def test_config_and_rebuild_carry_the_constraint(self):
        self.assertEqual(self.held.config()["water_constraint"], "column_zero")
        again = self.held.rebuild(self.held.weights.get_value())
        self.assertEqual(again.water_constraint, "column_zero")

    def test_save_round_trip_and_old_format_kept(self):
        with tempfile.TemporaryDirectory() as d:
            held_p, free_p = os.path.join(d, "held.npz"), os.path.join(d, "free.npz")
            self.held.save(held_p)
            self.free.save(free_p)
            self.assertEqual(NNBiasCorrection.from_file(held_p).water_constraint,
                             "column_zero")
            # A term without the constraint writes no key, so every existing
            # artifact keeps its exact format and loads as "none".
            self.assertNotIn("water_constraint", np.load(free_p).files)
            self.assertEqual(NNBiasCorrection.from_file(free_p).water_constraint,
                             "none")

    def test_names(self):
        self.assertEqual(WATER_CONSTRAINTS, ("none", "column_zero", "rain"))
        self.assertEqual(TERM_Q_PER_STATE_Q, 1000.0)


class TestOfflineStageThroughConstraint(unittest.TestCase):
    """Stage 1 calls ``mlp`` in normalised units, so it needs its own projection.

    The live term projects ``mlp(x) * out_scale``; the offline loss must score
    the same constrained output, or the warm start learns a sink the live term
    then deletes.
    """

    def setUp(self):
        self.w = _speedy_dsigma()
        n_io = 4 * NLEV
        k = jax.random.split(jax.random.key(5), 2)
        self.pred = jax.random.normal(k[0], (6, n_io))
        # unequal per-level scales: the projection must happen in physical units
        self.out_scale = 1e-6 * (1.0 + jax.random.uniform(k[1], (n_io,)))

    def _q_block(self, x):
        iq = FIELD_ORDER.index("specific_humidity")
        return x[:, iq * NLEV:(iq + 1) * NLEV]

    def test_conserves_water_in_physical_units(self):
        out = constrain_normalized_output(self.pred, self.out_scale, self.w)
        dq = self._q_block(out) * self._q_block(self.out_scale[None, :])
        scale = jnp.abs(self._q_block(self.pred * self.out_scale)) @ self.w
        self.assertTrue(np.all(np.abs(np.asarray(dq @ self.w))
                               <= 1e-5 * np.asarray(scale)))

    def test_leaves_temperature_and_winds_alone(self):
        out = constrain_normalized_output(self.pred, self.out_scale, self.w)
        iq = FIELD_ORDER.index("specific_humidity")
        keep = np.ones(4 * NLEV, dtype=bool)
        keep[iq * NLEV:(iq + 1) * NLEV] = False
        np.testing.assert_array_equal(np.asarray(out)[:, keep],
                                      np.asarray(self.pred)[:, keep])

    def test_constrained_mse_scores_the_projected_output(self):
        n_io = 4 * NLEV
        k = jax.random.split(jax.random.key(6), 3)
        feats = jax.random.normal(k[0], (50, n_io))
        targets = 1e-5 * jax.random.normal(k[1], (50, n_io))
        in_mean, in_std, out_scale = compute_norm_stats(feats, targets)
        layers = init_mlp(k[2], (n_io, 16, n_io), zero_last_layer=False)
        got = normalized_mse(layers, feats, targets, in_mean, in_std, out_scale,
                             water_constraint="column_zero", layer_weight=self.w)
        pred = jax.vmap(lambda f: mlp(f, layers, jax.nn.tanh))(
            (feats - in_mean) / in_std)
        pred = constrain_normalized_output(pred, out_scale, self.w)
        mask = jnp.asarray(corrected_feature_mask(NLEV, _CORRECT), pred.dtype)
        want = float(jnp.sum(mask * (pred - targets / out_scale) ** 2)
                     / (50 * jnp.sum(mask)))
        self.assertAlmostEqual(got, want, delta=1e-5 * want)

    def test_training_through_the_constraint_fits_a_conserving_target(self):
        n, n_io = 2000, 4 * NLEV
        k = jax.random.split(jax.random.key(7), 3)
        feats = jax.random.normal(k[0], (n, n_io))
        mask = jnp.asarray(corrected_feature_mask(NLEV, _CORRECT), feats.dtype)
        targets = (feats @ (0.5 * jax.random.normal(k[1], (n_io, n_io)))) * mask * 1e-5
        iq = FIELD_ORDER.index("specific_humidity")
        sl = slice(iq * NLEV, (iq + 1) * NLEV)
        targets = targets.at[:, sl].set(project_column_zero(targets[:, sl], self.w))
        in_mean, in_std, out_scale = compute_norm_stats(feats, targets)
        kw = dict(water_constraint="column_zero", layer_weight=self.w)
        zero = init_mlp(k[2], (n_io, 32, n_io), zero_last_layer=True)
        before = normalized_mse(zero, feats, targets, in_mean, in_std, out_scale, **kw)
        start = init_mlp(k[2], (n_io, 32, n_io), zero_last_layer=False)
        trained, _ = train(start, feats, targets, in_mean, in_std, out_scale,
                           steps=400, batch_size=256, lr=1e-2,
                           key=jax.random.key(1), **kw)
        after = normalized_mse(trained, feats, targets, in_mean, in_std, out_scale, **kw)
        self.assertLess(after, 0.3 * before)

    def test_column_zero_needs_the_layer_weights(self):
        n_io = 4 * NLEV
        x = jnp.zeros((4, n_io))
        with self.assertRaisesRegex(ValueError, "layer_weight"):
            normalized_mse(init_mlp(jax.random.key(0), (n_io, 4, n_io)), x, x,
                           jnp.zeros(n_io), jnp.ones(n_io), jnp.ones(n_io),
                           water_constraint="column_zero")

    def test_unknown_constraint_is_rejected_offline(self):
        n_io = 4 * NLEV
        x = jnp.zeros((4, n_io))
        with self.assertRaisesRegex(ValueError, "water_constraint"):
            normalized_mse(init_mlp(jax.random.key(0), (n_io, 4, n_io)), x, x,
                           jnp.zeros(n_io), jnp.ones(n_io), jnp.ones(n_io),
                           water_constraint="loss", layer_weight=self.w)


class TestRainConstraint(unittest.TestCase):
    """``rain``: the term may remove water, but only as non-negative rain.

    The network gets one extra output, a rain rate P >= 0 per column. The
    humidity tendency is projected so the column loses exactly P, and the
    condensation heat L*P goes into temperature at the levels the water left,
    so water and energy both close (ACnet-style, Beucler et al. 2021).
    """

    def setUp(self):
        self.state = _state(jax.random.key(1))
        self.dsigma = _speedy_dsigma()
        self.psa = self.state.normalized_surface_pressure
        kw = dict(nlev=NLEV, hidden=(16, 16), key=jax.random.key(3),
                  zero_last_layer=False, out_scale_per_day=1.0)
        self.rain = make_bias_correction(**kw, water_constraint="rain")
        self.rain.cache_coords(_coords())
        # The same network without its rain output, under column_zero: the
        # difference between the two is exactly the rain and its heating.
        layers = self.rain.weights.get_value()
        last = layers[-1]
        cut = (*layers[:-1], DenseWeights(kernel=last.kernel[:, :-1],
                                          bias=last.bias[:-1]))
        self.zero = NNBiasCorrection(cut, self.rain.in_mean.get_value(),
                                     self.rain.in_std.get_value(),
                                     self.rain.out_scale.get_value()[:-1],
                                     water_constraint="column_zero")
        self.zero.cache_coords(_coords())

    def _run(self, term):
        return term(self.state, {}, forcing=None, terrain=None)

    def _mass(self, field):
        """Column integral sum_k dp_k / g of a (nlev, 4, 3) field."""
        return _column_water(field, self.dsigma) * self.psa * jc.p0 / jc.grav

    def test_output_has_one_rain_slot(self):
        self.assertEqual(self.rain.weights.get_value()[-1].bias.shape, (4 * NLEV + 1,))
        self.assertEqual(self.rain.out_scale.get_value().shape, (4 * NLEV + 1,))

    def test_rain_is_non_negative_and_reported(self):
        _, diags = self._run(self.rain)
        rain = np.asarray(diags["bias_term_rain"])
        self.assertEqual(rain.shape, (4, 3))
        self.assertTrue(np.all(rain >= 0.0))
        self.assertGreater(float(rain.max()), 0.0)

    def test_column_loses_exactly_the_rain(self):
        tend, diags = self._run(self.rain)
        water = np.asarray(self._mass(tend.specific_humidity))
        rain = np.asarray(diags["bias_term_rain"])
        scale = np.asarray(self._mass(jnp.abs(tend.specific_humidity)))
        np.testing.assert_allclose(water, -rain, atol=float(1e-5 * scale.max()))

    def test_condensation_heat_matches_the_rain(self):
        r_tend, diags = self._run(self.rain)
        z_tend, _ = self._run(self.zero)
        heat = np.asarray(self._mass(r_tend.temperature - z_tend.temperature)) * jc.cpd
        np.testing.assert_allclose(heat, jc.alhc * np.asarray(diags["bias_term_rain"]),
                                   rtol=1e-3)
        lost = np.asarray(self._mass(r_tend.specific_humidity - z_tend.specific_humidity))
        np.testing.assert_allclose(lost, -np.asarray(diags["bias_term_rain"]), rtol=1e-3)

    def test_fresh_term_rains_almost_nothing(self):
        term = make_bias_correction(nlev=NLEV, hidden=(16, 16), water_constraint="rain")
        term.cache_coords(_coords())
        _, diags = self._run(term)
        per_day = float(np.max(np.asarray(diags["bias_term_rain"]))) * 86400.0
        self.assertAlmostEqual(per_day, float(jax.nn.softplus(RAIN_HEAD_OFFSET)), places=5)
        self.assertLess(per_day, 0.06)

    def test_needs_cache_coords(self):
        term = make_bias_correction(nlev=NLEV, hidden=(16, 16), water_constraint="rain")
        with self.assertRaisesRegex(RuntimeError, "cache_coords"):
            self._run(term)

    def test_save_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "rain.npz")
            self.rain.save(path)
            again = NNBiasCorrection.from_file(path)
        self.assertEqual(again.water_constraint, "rain")
        again.cache_coords(_coords())
        np.testing.assert_allclose(np.asarray(self._run(again)[1]["bias_term_rain"]),
                                   np.asarray(self._run(self.rain)[1]["bias_term_rain"]),
                                   rtol=1e-6)

    def test_offline_output_closes_with_the_rain_at_unit_surface_pressure(self):
        n_io = 4 * NLEV
        pred = jax.random.normal(jax.random.key(8), (6, n_io + 1))
        out_scale = jnp.concatenate([1e-6 * (1.0 + jax.random.uniform(
            jax.random.key(9), (n_io,))), jnp.array([1.0 / 86400.0])])
        out = constrain_normalized_output(pred, out_scale, self.dsigma,
                                          water_constraint="rain")
        self.assertEqual(out.shape, (6, n_io))
        iq = FIELD_ORDER.index("specific_humidity")
        sl = slice(iq * NLEV, (iq + 1) * NLEV)
        # offline q is in g/kg (project units); the column loses P at psa = 1
        dq = out[:, sl] * out_scale[sl] / TERM_Q_PER_STATE_Q
        rain = out_scale[-1] * jax.nn.softplus(pred[:, -1] + RAIN_HEAD_OFFSET)
        np.testing.assert_allclose(np.asarray(dq @ self.dsigma * jc.p0 / jc.grav),
                                   -np.asarray(rain), rtol=1e-3)

    def test_offline_training_runs_through_the_rain_form(self):
        n, n_io = 300, 4 * NLEV
        k = jax.random.split(jax.random.key(10), 3)
        feats = jax.random.normal(k[0], (n, n_io))
        targets = 1e-5 * jax.random.normal(k[1], (n, n_io))
        in_mean, in_std, out_scale = compute_norm_stats(feats, targets,
                                                        water_constraint="rain")
        self.assertEqual(out_scale.shape, (n_io + 1,))
        start = init_mlp(k[2], (n_io, 16, n_io + 1), zero_last_layer=False)
        kw = dict(water_constraint="rain", layer_weight=self.dsigma)
        trained, history = train(start, feats, targets, in_mean, in_std, out_scale,
                                 steps=50, batch_size=64, key=jax.random.key(1), **kw)
        self.assertTrue(np.isfinite(history[-1][1]))
        self.assertTrue(np.isfinite(normalized_mse(trained, feats, targets, in_mean,
                                                   in_std, out_scale, **kw)))

    def test_stats_file_holds_the_extra_rain_scale(self):
        # The rain form has one more output than input feature, so out_scale
        # cannot share the inputs' dimension in the saved stats file.
        n_io = 4 * NLEV
        stats = norm_stats_dataset(np.zeros(n_io), np.ones(n_io),
                                   np.ones(n_io + 1))
        self.assertEqual(stats.sizes["feature"], n_io)
        self.assertEqual(stats.sizes["output"], n_io + 1)
        with tempfile.TemporaryDirectory() as tmp:
            stats.to_netcdf(os.path.join(tmp, "stats.nc"))


if __name__ == "__main__":
    unittest.main()
