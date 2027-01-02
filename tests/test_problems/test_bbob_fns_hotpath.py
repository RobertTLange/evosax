"""Tests for BBOB hot-path optimizations, batched Gallagher kernels, and 1D fixes."""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import pytest
from evosax.problems import BBOBProblem
from evosax.problems.bbob.bbob_fns import (
    bbob_batch_fns,
    bbob_fns,
    f_pen,
    transform_asy,
    transform_osz,
)


def _random_rotation(key: jax.Array, dim: int) -> jax.Array:
    q, r = jnp.linalg.qr(jax.random.normal(key, (dim, dim)))
    signs = jnp.sign(jnp.diag(r))
    signs = jnp.where(signs == 0.0, 1.0, signs)
    return q * signs[None, :]


@pytest.mark.parametrize("fn_name", sorted(bbob_batch_fns.keys()))
def test_gallagher_batch_matches_vmap_orthogonal_and_general(fn_name):
    """Batched Gallagher evaluators must match vmapped scalar evaluators."""
    key = jax.random.key(11)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    max_num_dims, num_dims, pop_size = 10, 6, 16

    R_ortho = _random_rotation(k1, max_num_dims)
    # Non-orthogonal SPD transform exercises the general quadratic path cleanly.
    R_general = R_ortho @ jnp.diag(jnp.linspace(0.6, 1.4, max_num_dims)) @ R_ortho.T
    Q = _random_rotation(k2, max_num_dims)
    x_opt = jax.random.uniform(k3, (max_num_dims,), minval=-3.5, maxval=3.5)
    xs = jax.random.uniform(k4, (pop_size, max_num_dims), minval=-5.5, maxval=5.5)

    vmapped_fn = jax.jit(
        jax.vmap(bbob_fns[fn_name], in_axes=(0, None, None, None, None))
    )
    batched_fn = jax.jit(bbob_batch_fns[fn_name])

    for R in (R_ortho, R_general):
        v_ref, p_ref = vmapped_fn(xs, x_opt, R, Q, num_dims)
        v_bat, p_bat = batched_fn(xs, x_opt, R, Q, num_dims)
        assert jnp.all(jnp.isfinite(v_ref))
        assert jnp.allclose(v_bat, v_ref, rtol=1e-4, atol=1e-4)
        assert jnp.allclose(p_bat, p_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "fn_name", [name for name in sorted(bbob_fns.keys()) if name != "lunacek"]
)
def test_bbob_functions_finite_in_1d(fn_name):
    """All 1D-capable BBOB functions must return finite (val, pen) tuples."""
    fn = bbob_fns[fn_name]
    x_opt = jnp.array([1.2])
    x = jnp.array([[0.5], [1.2], [6.0], [-2.0]])
    R = jnp.eye(1)
    Q = jnp.eye(1)

    val, pen = jax.jit(jax.vmap(fn, in_axes=(0, None, None, None, None)))(
        x, x_opt, R, Q, 1
    )
    assert val.shape == (4,)
    assert pen.shape == (4,)
    assert jnp.all(jnp.isfinite(val))
    assert jnp.all(jnp.isfinite(pen))
    assert jnp.all(pen >= 0.0)


@pytest.mark.parametrize(
    "fn_name", ["schaffers_f7", "schaffers_f7_ill_cond", "griewank_rosenbrock"]
)
def test_bbob_active_1d_in_padded_space_is_finite(fn_name):
    """Active num_dims=1 in a padded vector must not divide by zero."""
    fn = bbob_fns[fn_name]
    x_opt = jnp.array([1.2, 9.0, 9.0, 9.0])
    xs = jnp.array([[0.5, 10.0, -10.0, 10.0], [1.2, 10.0, -10.0, 10.0]])
    R = jnp.eye(4)
    Q = jnp.eye(4)

    val, pen = jax.jit(jax.vmap(fn, in_axes=(0, None, None, None, None)))(
        xs, x_opt, R, Q, 1
    )
    assert jnp.all(jnp.isfinite(val))
    assert jnp.all(jnp.isfinite(pen))


@pytest.mark.parametrize("fn_name", sorted(bbob_fns.keys()))
def test_bbob_problem_eval_matches_meta_problem_and_scans(fn_name):
    """BBOBProblem.eval must match MetaBBOBProblem.eval and compose with jit/scan."""
    key = jax.random.key(7)
    problem = BBOBProblem(fn_name=fn_name, num_dims=6, seed=7)
    state = problem.init(key)
    xs = jax.random.uniform(key, (12, 6), minval=-5.0, maxval=5.0)

    fit_direct, state_direct, info_direct = problem.eval(key, xs, state)
    fit_meta, state_meta, info_meta = problem.meta_problem.eval(
        key, xs, state, problem._params
    )

    assert jnp.allclose(fit_direct, fit_meta, rtol=1e-4, atol=1e-4)
    assert jnp.allclose(
        info_direct["fn_pen"], info_meta["fn_pen"], rtol=1e-5, atol=1e-5
    )
    assert state_direct.counter == state_meta.counter

    def scan_body(carry, _):
        st = carry
        fit, st, _ = problem.eval(key, xs, st)
        return st, fit

    final_state, fits = jax.jit(
        lambda x: jax.lax.scan(scan_body, state, None, length=4)
    )(xs)
    assert final_state.counter == 4
    assert fits.shape == (4, 12)
    assert jnp.all(jnp.isfinite(fits))


@pytest.mark.parametrize("noise_model", ["gaussian", "uniform", "cauchy", "additive"])
def test_bbob_visualize_2d_works_with_noise_models(noise_model):
    """visualize_2d must pass a scalar PRNG key so noisy problems render cleanly."""
    problem = BBOBProblem(
        fn_name="sphere",
        num_dims=2,
        noise_config={"noise_model_name": noise_model, "use_stabilization": True},
        seed=0,
    )
    fig = problem.visualize_2d(jax.random.key(0))
    plt.close(fig)


def test_transform_osz_and_asy_have_finite_gradients_at_zero_and_negative():
    """Double-where guards in transform_osz and transform_asy prevent NaN gradients."""
    x = jnp.array([-2.5, 0.0, 3.0])

    g_osz = jax.grad(lambda z: jnp.sum(transform_osz(z)))(x)
    g_asy = jax.grad(lambda z: jnp.sum(transform_asy(z, 0.5, 3)))(x)
    g_pen = jax.grad(lambda z: f_pen(z, 3))(jnp.array([-6.0, 0.0, 7.0]))

    assert jnp.all(jnp.isfinite(g_osz))
    assert jnp.all(jnp.isfinite(g_asy))
    assert jnp.all(jnp.isfinite(g_pen))
    assert jnp.isclose(g_asy[0], 1.0)
    assert jnp.isclose(g_asy[1], 1.0)
