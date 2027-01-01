"""Tests for BBOB noise models."""

import math

import jax
import jax.numpy as jnp
from evosax.problems.bbob.bbob_noise import NoiseParams, cauchy_noise


def test_cauchy_noise_matches_reference_ratio_formula():
    """cauchy_noise must divide Gaussian by |Gaussian| + 1e-8 per BBOB Eq. 3."""
    noise_params = NoiseParams(
        noise_id=jnp.array(0),
        gaussian_beta=jnp.array(0.1),
        uniform_alpha=jnp.array(0.1),
        uniform_beta=jnp.array(0.1),
        cauchy_alpha=jnp.array(1.0),
        cauchy_p=jnp.array(0.5),
        additive_std=jnp.array(0.1),
    )
    fn_val = jnp.array([0.0, 10.0, -5.0, 100.0])
    key = jax.random.key(7)
    key_1, key_2, key_3 = jax.random.split(key, 3)

    indicator = jax.random.uniform(key_1, shape=fn_val.shape) < noise_params.cauchy_p
    expected_cauchy = jax.random.normal(key_2, shape=fn_val.shape) / (
        jnp.abs(jax.random.normal(key_3, shape=fn_val.shape)) + 1e-8
    )
    expected = fn_val + noise_params.cauchy_alpha * jnp.maximum(
        0.0, 1000.0 + indicator * expected_cauchy
    )

    actual = cauchy_noise(key, fn_val, noise_params)
    assert jnp.allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_cauchy_noise_produces_standard_cauchy_distribution():
    """Deviations from 1000 with p=1, alpha=1 must match standard Cauchy statistics."""
    n_samples = 20_000
    noise_params = NoiseParams(
        noise_id=jnp.array(0),
        gaussian_beta=jnp.array(0.1),
        uniform_alpha=jnp.array(0.1),
        uniform_beta=jnp.array(0.1),
        cauchy_alpha=jnp.array(1.0),
        cauchy_p=jnp.array(1.0),
        additive_std=jnp.array(0.1),
    )
    keys = jax.random.split(jax.random.key(0), n_samples)
    samples = jax.vmap(lambda k: cauchy_noise(k, jnp.array(0.0), noise_params))(keys)
    deviations = jnp.abs(samples - 1000.0)

    # Standard Cauchy quantiles: P(|C| <= 0.25) = (2/pi)*atan(0.25) ~= 0.1556,
    # P(|C| > 1) = 0.5, P(|C| > 10) = (2/pi)*atan(0.1) ~= 0.0635.
    # Dividing by Uniform[0, 1] yields ~0.119, ~0.478, and ~0.079 instead.
    frac_le_025 = float(jnp.mean(deviations <= 0.25))
    frac_gt_1 = float(jnp.mean(deviations > 1.0))
    frac_gt_10 = float(jnp.mean(deviations > 10.0))
    assert math.isclose(frac_le_025, 2.0 * math.atan(0.25) / math.pi, abs_tol=0.015)
    assert math.isclose(frac_gt_1, 0.5, abs_tol=0.015)
    assert math.isclose(frac_gt_10, 2.0 * math.atan(0.1) / math.pi, abs_tol=0.01)
