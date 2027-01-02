"""Tests for iAMaLGaM_Full triangular-solve SDR, singular covariance, and NaN safety."""

import jax
import jax.numpy as jnp
from evosax.algorithms import iAMaLGaM_Full, iAMaLGaM_Univariate


def test_iamalgam_full_sdr_matches_explicit_inverse_on_spd_covariance():
    """Triangular solve SDR must match explicit Cholesky inverse on SPD matrices."""
    key = jax.random.key(7)
    algo = iAMaLGaM_Full(population_size=16, solution=jnp.zeros(8))
    A = jax.random.normal(key, (8, 8))
    C = A @ A.T + 0.5 * jnp.eye(8)
    mean = jax.random.normal(jax.random.fold_in(key, 1), (8,))
    elites = jax.random.normal(jax.random.fold_in(key, 2), (8, 8))
    imp_mask = jnp.array([True, True, True, False, False, False, False, False])

    sdr_opt = algo.standard_deviation_ratio(imp_mask, elites, C, mean)

    avg_imp = jnp.mean(elites[:3], axis=0)
    L = jax.scipy.linalg.cholesky(C, lower=True)
    sdr_ref = jnp.max(jnp.abs(jnp.linalg.inv(L) @ (avg_imp - mean)))

    assert jnp.isclose(sdr_opt, sdr_ref, rtol=1e-5, atol=1e-5)


def test_iamalgam_full_sdr_handles_singular_and_non_spd_covariance():
    """Rank-deficient or slightly non-SPD C must remain finite instead of NaN."""
    algo = iAMaLGaM_Full(population_size=10, solution=jnp.zeros(4))
    mean = jnp.zeros(4)
    elites = jnp.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    imp_mask = jnp.array([True, True, False, False, False])

    # Rank-1 covariance (strictly singular)
    v = jnp.array([1.0, 0.0, 0.0, 0.0])
    C_rank1 = jnp.outer(v, v)
    sdr_rank1 = jax.jit(
        lambda c: algo.standard_deviation_ratio(imp_mask, elites, c, mean)
    )(C_rank1)
    assert jnp.isfinite(sdr_rank1)
    assert sdr_rank1 > 0.0

    # Slightly negative eigenvalue from numerical drift
    C_neg = jnp.diag(jnp.array([1.0, -1e-7, 0.0, 0.5]))
    sdr_neg = jax.jit(
        lambda c: algo.standard_deviation_ratio(imp_mask, elites, c, mean)
    )(C_neg)
    assert jnp.isfinite(sdr_neg)
    assert sdr_neg > 0.0

    # Zero improvement mask should return 0.0 instead of 0/0 NaN
    sdr_empty = jax.jit(
        lambda m: algo.standard_deviation_ratio(m, elites, jnp.eye(4), mean)
    )(jnp.zeros_like(imp_mask))
    assert sdr_empty == 0.0


def test_iamalgam_full_excludes_nan_fitness_from_elites():
    """Failed NaN evaluations must not enter elites or poison mean/covariance."""
    key = jax.random.key(3)
    algo = iAMaLGaM_Full(population_size=8, solution=jnp.zeros(4))
    params = algo.default_params
    state = algo.init(key, jnp.ones(4), params)
    pop, state = algo.ask(key, state, params)

    fitness = jnp.sum(pop**2, axis=-1).at[0].set(jnp.nan).at[1].set(jnp.nan)
    new_state, metrics = algo.tell(key, pop, fitness, state, params)

    assert jnp.all(jnp.isfinite(new_state.mean))
    assert jnp.all(jnp.isfinite(new_state.C))
    assert jnp.all(jnp.isfinite(new_state.mean_shift))
    assert jnp.isfinite(new_state.c_mult)
    assert jnp.isfinite(metrics["best_fitness"])

    # When all evaluations fail, state must still stay finite without NaN elites
    all_nan = jnp.full((8,), jnp.nan)
    pop_finite = jnp.ones((8, 4))
    st_all_nan, _ = algo.tell(key, pop_finite, all_nan, state, params)
    assert jnp.all(jnp.isfinite(st_all_nan.mean))
    assert jnp.all(jnp.isfinite(st_all_nan.C))


def test_iamalgam_population_size_one_is_valid_and_jittable():
    """population_size=1 must not raise ZeroDivisionError for Full or Univariate."""
    key = jax.random.key(9)
    for cls in (iAMaLGaM_Full, iAMaLGaM_Univariate):
        algo = cls(population_size=1, solution=jnp.zeros(4))
        params = algo.default_params
        state = algo.init(key, jnp.zeros(4), params)

        def step(carry, _):
            k, st = carry
            k, ka, kt = jax.random.split(k, 3)
            pop, st = algo.ask(ka, st, params)
            fit = jnp.sum(pop**2, axis=-1)
            st, metrics = algo.tell(kt, pop, fit, st, params)
            return (k, st), metrics["best_fitness"]

        (_, final_state), hist = jax.jit(
            lambda k, s: jax.lax.scan(step, (k, s), None, length=5)
        )(key, state)
        assert hist.shape == (5,)
        assert jnp.all(jnp.isfinite(hist))
        assert jnp.all(jnp.isfinite(final_state.mean))
        assert jnp.all(jnp.isfinite(final_state.C))


def test_iamalgam_full_vmap_scan_composability():
    """iAMaLGaM_Full must remain composable with jax.jit, jax.vmap, and jax.lax.scan."""
    key = jax.random.key(17)
    algo = iAMaLGaM_Full(population_size=12, solution=jnp.zeros(6))
    params = algo.default_params

    def single_run(run_key, init_mean):
        state = algo.init(run_key, init_mean, params)

        def body(carry, _):
            k, st = carry
            k, ka, kt = jax.random.split(k, 3)
            pop, st = algo.ask(ka, st, params)
            fit = jnp.sum(pop**2, axis=-1)
            st, metrics = algo.tell(kt, pop, fit, st, params)
            return (k, st), metrics["best_fitness"]

        (_, final_st), hist = jax.lax.scan(body, (run_key, state), None, length=8)
        return final_st.mean, hist

    keys = jax.random.split(key, 4)
    means = jax.random.normal(jax.random.fold_in(key, 1), (4, 6))
    final_means, hists = jax.jit(jax.vmap(single_run))(keys, means)

    assert final_means.shape == (4, 6)
    assert hists.shape == (4, 8)
    assert jnp.all(jnp.isfinite(final_means))
    assert jnp.all(jnp.isfinite(hists))
