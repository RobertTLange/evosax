"""Tests for xNES and CMA_ES BLAS GEMM hot-path optimizations and P=1 safety."""

import jax
import jax.numpy as jnp
from evosax.algorithms import CMA_ES, SV_CMA_ES, Rm_ES, Sep_CMA_ES, xNES


def test_xnes_tell_matches_outer_einsum_for_zero_and_nonzero_sum_weights():
    """GEMM grad_M must match explicit vmap(outer)+einsum even when sum(w) != 0."""
    key = jax.random.key(5)
    D = 12
    P = 32
    algo = xNES(population_size=P, solution=jnp.zeros(D))
    params = algo.default_params

    k1, k2, k3 = jax.random.split(key, 3)
    mean0 = jax.random.normal(k1, (D,))
    Q, _ = jnp.linalg.qr(jax.random.normal(k2, (D, D)))
    if float(jnp.linalg.det(Q)) < 0.0:
        Q = Q.at[:, 0].set(-Q[:, 0])
    state = algo.init(k3, mean0, params).replace(B=Q, std=jnp.asarray(0.7))
    z = jax.random.normal(jax.random.fold_in(key, 4), (P, D))
    state = state.replace(z=z)
    pop = state.mean + state.std * (z @ state.B.T)

    for custom_weights in (
        params.weights,  # zero-sum standard xNES weights
        jax.random.normal(jax.random.fold_in(key, 5), (P,)),  # non-zero-sum weights
    ):
        new_state = jax.jit(lambda f: algo._tell(key, pop, f, state, params))(
            custom_weights
        )

        # Explicit reference
        grad_mean_ref = -state.std * state.B @ jnp.dot(custom_weights, state.z)
        grad_M_ref = jnp.einsum(
            "i,ijk->jk",
            custom_weights,
            jax.vmap(jnp.outer)(state.z, state.z) - jnp.eye(D),
        )
        grad_std_ref = jnp.trace(grad_M_ref) / D
        std_ref = state.std * jnp.exp(0.5 * state.lr_std * grad_std_ref)
        grad_B_ref = grad_M_ref - grad_std_ref * jnp.eye(D)
        B_ref = state.B @ jax.scipy.linalg.expm(0.5 * params.lr_B * grad_B_ref)

        assert jnp.allclose(new_state.mean, state.mean - grad_mean_ref, atol=1e-5)
        assert jnp.allclose(new_state.std, std_ref, rtol=1e-4, atol=1e-5)
        assert jnp.allclose(new_state.B, B_ref, rtol=1e-4, atol=1e-4)
        assert jnp.isclose(jnp.linalg.det(new_state.B), 1.0, atol=1e-4)


def test_cma_es_ask_and_rank_mu_match_explicit_formulas():
    """(z * D) @ B.T and GEMM rank_mu must match explicit diag/einsum formulas."""
    key = jax.random.key(13)
    D = 16
    P = 48
    algo = CMA_ES(population_size=P, solution=jnp.zeros(D))
    params = algo.default_params

    k1, k2, k3 = jax.random.split(key, 3)
    B, _ = jnp.linalg.qr(jax.random.normal(k1, (D, D)))
    eigvals = jnp.linspace(0.25, 4.0, D)
    D_vec = jnp.sqrt(eigvals)
    C = (B * eigvals) @ B.T
    mean = jax.random.normal(k2, (D,))
    state = algo.init(k3, mean, params).replace(C=C, B=B, D=D_vec, std=jnp.asarray(0.8))

    pop_opt, state_after = jax.jit(lambda k, s: algo._ask(k, s, params))(key, state)
    z_raw = jax.random.normal(key, (P, D))
    pop_ref = mean + state.std * ((z_raw @ jnp.diag(state_after.D).T) @ state_after.B.T)
    assert jnp.allclose(pop_opt, pop_ref, rtol=1e-5, atol=1e-5)
    assert jnp.allclose(
        (state_after.B * (state_after.D**2)) @ state_after.B.T, C, atol=1e-4
    )

    # Verify rank_mu with mixed positive and negative weights
    y_k = jax.random.normal(jax.random.fold_in(key, 10), (P, D))
    fitness = params.weights
    C_inv_sqrt_y_k = (y_k @ state.B) * (1 / state.D) @ state.B.T
    rmu_opt = jax.jit(lambda f, y, ci: algo.rank_mu(f, y, ci))(
        fitness, y_k, C_inv_sqrt_y_k
    )
    w_o = fitness * jnp.where(
        fitness >= 0,
        1.0,
        D / jnp.clip(jnp.sum(jnp.square(C_inv_sqrt_y_k), axis=-1), min=1e-8),
    )
    rmu_ref = jnp.einsum("i,ij,ik->jk", w_o, y_k, y_k)
    assert jnp.allclose(rmu_opt, rmu_ref, rtol=1e-5, atol=1e-5)


def test_cma_es_and_subclasses_population_size_one_are_finite():
    """population_size=1 must produce finite params and run cleanly in jit(scan)."""
    key = jax.random.key(21)
    param_factories = (
        lambda: CMA_ES(population_size=1, solution=jnp.zeros(4)),
        lambda: Rm_ES(population_size=1, solution=jnp.zeros(4)),
        lambda: Sep_CMA_ES(population_size=1, solution=jnp.zeros(4)),
        lambda: SV_CMA_ES(population_size=1, solution=jnp.zeros(4), num_populations=2),
    )
    for make_algo in param_factories:
        params = make_algo().default_params
        assert jnp.all(jnp.isfinite(params.weights))
        assert jnp.isfinite(params.mu_eff)
        assert jnp.isfinite(params.c_std)
        assert jnp.isfinite(params.d_std)
        assert jnp.isfinite(params.c_c)
        assert jnp.isfinite(params.c_1)
        assert jnp.isfinite(params.c_mu)
        assert jnp.isfinite(params.chi_n)

    for make_algo in (
        lambda: CMA_ES(population_size=1, solution=jnp.zeros(4)),
        lambda: Rm_ES(population_size=1, solution=jnp.zeros(4)),
        lambda: Sep_CMA_ES(population_size=1, solution=jnp.zeros(4)),
    ):
        algo = make_algo()
        params = algo.default_params
        state = algo.init(key, jnp.ones(4), params)

        def step(carry, _):
            k, st = carry
            k, ka, kt = jax.random.split(k, 3)
            pop, st = algo.ask(ka, st, params)
            fit = jnp.sum(pop**2, axis=-1)
            st, metrics = algo.tell(kt, pop, fit, st, params)
            return (k, st), metrics["best_fitness"]

        (_, final_st), hist = jax.jit(
            lambda k, s: jax.lax.scan(step, (k, s), None, length=5)
        )(key, state)
        assert hist.shape == (5,)
        assert jnp.all(jnp.isfinite(hist))
        assert jnp.all(jnp.isfinite(final_st.mean))

    # SV_CMA_ES(population_size=2, num_populations=2) exercises CMA_ES P=1 path
    sv_algo = SV_CMA_ES(population_size=2, solution=jnp.zeros(4), num_populations=2)
    sv_params = sv_algo.default_params
    sv_state = sv_algo.init(key, jnp.ones((2, 4)), sv_params)
    sv_pop, _ = jax.jit(lambda k, s: sv_algo.ask(k, s, sv_params))(key, sv_state)
    assert sv_pop.shape == (4, 4)
    assert jnp.all(jnp.isfinite(sv_pop))


def test_xnes_and_cma_es_vmap_scan_composability():
    """xNES and CMA_ES must remain composable under jit(vmap(scan))."""
    key = jax.random.key(29)
    for Cls in (xNES, CMA_ES):
        algo = Cls(population_size=16, solution=jnp.zeros(6))
        params = algo.default_params

        def run_one(rk, init_mean):
            st0 = algo.init(rk, init_mean, params)

            def body(carry, _):
                k, st = carry
                k, ka, kt = jax.random.split(k, 3)
                pop, st = algo.ask(ka, st, params)
                fit = jnp.sum(pop**2, axis=-1)
                st, m = algo.tell(kt, pop, fit, st, params)
                return (k, st), m["best_fitness"]

            (_, st_f), hist = jax.lax.scan(body, (rk, st0), None, length=10)
            return st_f.mean, hist

        keys = jax.random.split(key, 4)
        means = jax.random.normal(jax.random.fold_in(key, 1), (4, 6))
        final_means, hists = jax.jit(jax.vmap(run_one))(keys, means)
        assert final_means.shape == (4, 6)
        assert hists.shape == (4, 10)
        assert jnp.all(jnp.isfinite(final_means))
        assert jnp.all(jnp.isfinite(hists))
