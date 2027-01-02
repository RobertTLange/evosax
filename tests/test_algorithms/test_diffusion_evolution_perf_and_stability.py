"""Tests for DiffusionEvolution GEMM denoiser, log-space stability, and NaN safety."""

import jax
import jax.numpy as jnp
from evosax.algorithms import DiffusionEvolution
from evosax.algorithms.population_based.diffusion_evolution import (
    cosine_schedule,
    ddim_schedule,
    ddpm_schedule,
    estimate_x_0,
    fitness_mapping_energy,
)


def _reference_estimate_x_0(population, population_latent, fitness, alpha):
    """Direct O(N^2 D) Gaussian denoiser without denominator clip bias."""
    sqrt_alpha = jnp.sqrt(alpha)
    std = jnp.sqrt(1.0 - alpha)
    diff = population_latent[:, None, :] - sqrt_alpha * population_latent[None, :, :]
    dist_sq = jnp.sum(diff**2, axis=-1)
    log_w = jnp.log(fitness)[None, :] - 0.5 * dist_sq / (std**2)
    weights = jax.nn.softmax(log_w, axis=-1)
    return weights @ population


def test_estimate_x_0_matches_reference_across_alphas_and_projections():
    """GEMM + log-space estimate_x_0 must match direct Gaussian denoiser."""
    key = jax.random.key(11)
    k1, k2, k3 = jax.random.split(key, 3)
    pop = jax.random.normal(k1, (64, 24))
    proj = jax.random.normal(k2, (24, 12)) / jnp.sqrt(24)
    lat = pop @ proj
    fitness = jax.nn.softmax(jax.random.normal(k3, (64,))) + 1e-3

    for alpha in (0.1, 0.5, 0.9, 0.99):
        a = jnp.asarray(alpha)
        out = jax.jit(estimate_x_0)(pop, lat, fitness, a)
        ref = jax.jit(_reference_estimate_x_0)(pop, lat, fitness, a)
        assert jnp.allclose(out, ref, rtol=1e-4, atol=1e-5)


def test_estimate_x_0_midpoint_shift_avoids_cancellation_at_large_offset():
    """Large mean offset with alpha near 1 must not suffer float32 GEMM cancellation."""
    key = jax.random.key(19)
    pop = 1000.0 + jax.random.normal(key, (48, 12))
    fitness = jnp.linspace(0.5, 1.5, 48)
    alpha = jnp.asarray(0.9999)

    out = jax.jit(estimate_x_0)(pop, pop, fitness, alpha)
    ref = jax.jit(_reference_estimate_x_0)(pop, pop, fitness, alpha)

    assert jnp.all(jnp.isfinite(out))
    assert jnp.allclose(out, ref, rtol=1e-3, atol=5e-3)


def test_estimate_x_0_scale_invariance_and_zero_fitness_safety():
    """estimate_x_0 must stay scale-invariant for tiny/huge weights and safe at zero."""
    key = jax.random.key(23)
    pop = 5.0 + jax.random.normal(key, (32, 64))
    base_fit = jax.nn.softmax(jax.random.normal(jax.random.fold_in(key, 1), (32,)))
    alpha = jnp.asarray(0.9999)

    out_base = jax.jit(estimate_x_0)(pop, pop, base_fit, alpha)
    out_tiny = jax.jit(estimate_x_0)(pop, pop, base_fit * 1e-12, alpha)
    out_huge = jax.jit(estimate_x_0)(pop, pop, base_fit * 1e12, alpha)

    assert jnp.allclose(out_base, out_tiny, rtol=1e-4, atol=1e-4)
    assert jnp.allclose(out_base, out_huge, rtol=1e-4, atol=1e-4)
    assert float(jnp.min(out_base)) > 2.0  # stayed near +5.0, not collapsed to 0

    # All-zero fitness returns finite zeros cleanly
    out_zero = jax.jit(estimate_x_0)(pop, pop, jnp.zeros((32,)), alpha)
    assert jnp.all(jnp.isfinite(out_zero))
    assert jnp.allclose(out_zero, 0.0)


def test_fitness_mapping_energy_and_ask_survive_nan_and_inf_fitness():
    """Non-finite fitness entries get zero weight instead of poisoning all weights."""
    fit_clean = jnp.array([1.0, 2.0, 3.0, 4.0])
    w_clean = fitness_mapping_energy(fit_clean, temperature=1.0)

    for bad_val in (jnp.nan, jnp.inf, -jnp.inf):
        fit_mixed = fit_clean.at[1].set(bad_val)
        w_mixed = fitness_mapping_energy(fit_mixed, temperature=1.0)
        assert jnp.all(jnp.isfinite(w_mixed))
        assert w_mixed[1] == 0.0
        assert jnp.allclose(
            w_mixed[jnp.array([0, 2, 3])], w_clean[jnp.array([0, 2, 3])]
        )

    # All non-finite fitness (e.g. right after init) must remain finite
    for bad_val in (jnp.nan, jnp.inf, -jnp.inf):
        w_all_bad = fitness_mapping_energy(jnp.full((8,), bad_val))
        assert jnp.all(jnp.isfinite(w_all_bad))

    # End-to-end ask/tell with a NaN and inf candidate must keep population finite
    key = jax.random.key(31)
    algo = DiffusionEvolution(
        population_size=16, solution=jnp.zeros(6), num_generations=16
    )
    params = algo.default_params
    pop0 = jax.random.normal(key, (16, 6))
    fit0 = jnp.sum(pop0**2, axis=-1).at[0].set(jnp.nan).at[1].set(jnp.inf)
    state = algo.init(key, pop0, fit0, params)

    pop1, state = algo.ask(key, state, params)
    assert jnp.all(jnp.isfinite(pop1))
    fit1 = jnp.sum(pop1**2, axis=-1).at[3].set(jnp.nan)
    state, metrics = algo.tell(key, pop1, fit1, state, params)
    assert jnp.isfinite(metrics["best_fitness"])


def test_diffusion_evolution_schedules_and_vmap_scan():
    """All alpha schedules, latent projections, and P=1 compose with vmap/scan."""
    key = jax.random.key(41)
    for sched in (cosine_schedule, ddim_schedule, ddpm_schedule):
        for d_lat in (None, 4):
            algo = DiffusionEvolution(
                population_size=12,
                solution=jnp.zeros(6),
                num_generations=10,
                alpha_schedule=sched,
                num_latent_dims=d_lat,
            )
            params = algo.default_params

            def run_one(rk, mean_shift):
                pop0 = mean_shift + jax.random.normal(rk, (12, 6))
                fit0 = jnp.sum(pop0**2, axis=-1)
                st0 = algo.init(rk, pop0, fit0, params)

                def step(carry, _):
                    k, st = carry
                    k, ka, kt = jax.random.split(k, 3)
                    pop, st = algo.ask(ka, st, params)
                    fit = jnp.sum(pop**2, axis=-1)
                    st, m = algo.tell(kt, pop, fit, st, params)
                    return (k, st), m["best_fitness"]

                (_, st_f), hist = jax.lax.scan(step, (rk, st0), None, length=6)
                return st_f.population, hist

            keys = jax.random.split(key, 3)
            shifts = jnp.zeros((3, 6))
            pops, hists = jax.jit(jax.vmap(run_one))(keys, shifts)
            assert pops.shape == (3, 12, 6)
            assert hists.shape == (3, 6)
            assert jnp.all(jnp.isfinite(pops))
            assert jnp.all(jnp.isfinite(hists))

    # population_size=1 edge case
    algo1 = DiffusionEvolution(
        population_size=1, solution=jnp.zeros(4), num_generations=6
    )
    params1 = algo1.default_params
    st1 = algo1.init(key, jnp.ones((1, 4)), jnp.array([4.0]), params1)
    pop1, _ = jax.jit(lambda k, s: algo1.ask(k, s, params1))(key, st1)
    assert pop1.shape == (1, 4)
    assert jnp.all(jnp.isfinite(pop1))
