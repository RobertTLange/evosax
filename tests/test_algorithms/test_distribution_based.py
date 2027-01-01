"""Tests for distribution-based algorithms."""

import jax
import jax.numpy as jnp
import optax
from evosax.algorithms.distribution_based import (
    ASEBO,
    CR_FM_NES,
    LM_MA_ES,
    MA_ES,
    Open_ES,
    Rm_ES,
    SV_Open_ES,
    distribution_based_algorithms,
    iAMaLGaM_Full,
    iAMaLGaM_Univariate,
    xNES,
)


def test_run(
    distribution_based_algorithm_name,
    key,
    num_generations,
    population_size,
    bbob_problem,
):
    """Instantiate algo and test API."""
    # Get the algorithm class from the name
    AlgorithmClass = distribution_based_algorithms[distribution_based_algorithm_name]

    # Initialize algo
    solution = bbob_problem.sample(key)
    if distribution_based_algorithm_name in ["RandomSearch"]:
        algo = AlgorithmClass(
            population_size=population_size,
            solution=solution,
            sampling_fn=bbob_problem.sample,
        )
    elif distribution_based_algorithm_name in ["SV_CMA_ES", "SV_Open_ES"]:
        num_populations = 2
        algo = AlgorithmClass(
            population_size=population_size,
            num_populations=num_populations,
            solution=solution,
        )
    else:
        algo = AlgorithmClass(population_size=population_size, solution=solution)

    # Use default parameters
    params = algo.default_params

    # Get initial mean
    if distribution_based_algorithm_name in ["SV_CMA_ES", "SV_Open_ES"]:
        key, subkey = jax.random.split(key)
        keys = jax.random.split(subkey, num_populations)
        mean_init = jax.vmap(bbob_problem.sample)(keys)
    else:
        key, subkey = jax.random.split(key)
        mean_init = bbob_problem.sample(subkey)

    # Initialize state
    key, subkey = jax.random.split(key)
    state = algo.init(subkey, mean_init, params)

    # Initialize problem state
    key, subkey = jax.random.split(key)
    problem_state = bbob_problem.init(subkey)

    best_fitness = []
    for _ in range(num_generations):
        key, key_ask, key_tell = jax.random.split(key, 3)

        # Ask
        population, state = algo.ask(key_ask, state, params)

        # Eval using BBOB problem
        fitness, problem_state, _ = bbob_problem.eval(
            key_tell, population, problem_state
        )

        # Tell
        state, metrics = algo.tell(key_tell, population, fitness, state, params)

        best_fitness.append(metrics["best_fitness"])

    assert len(best_fitness) == num_generations


def test_run_scan(
    distribution_based_algorithm_name,
    key,
    num_generations,
    population_size,
    bbob_problem,
):
    """Instantiate algo and test API using scan."""
    # Get the algorithm class from the name
    AlgorithmClass = distribution_based_algorithms[distribution_based_algorithm_name]

    # Initialize algo
    solution = bbob_problem.sample(key)
    if distribution_based_algorithm_name in ["RandomSearch"]:
        algo = AlgorithmClass(
            population_size=population_size,
            solution=solution,
            sampling_fn=bbob_problem.sample,
        )
    elif distribution_based_algorithm_name in ["SV_CMA_ES", "SV_Open_ES"]:
        num_populations = 2
        algo = AlgorithmClass(
            population_size=population_size,
            num_populations=num_populations,
            solution=solution,
        )
    else:
        algo = AlgorithmClass(population_size=population_size, solution=solution)

    # Use default parameters
    params = algo.default_params

    # Get initial mean
    if distribution_based_algorithm_name in ["SV_CMA_ES", "SV_Open_ES"]:
        key, subkey = jax.random.split(key)
        keys = jax.random.split(subkey, num_populations)
        mean_init = jax.vmap(bbob_problem.sample)(keys)
    else:
        key, subkey = jax.random.split(key)
        mean_init = bbob_problem.sample(subkey)

    # Initialize state
    key, subkey = jax.random.split(key)
    state = algo.init(subkey, mean_init, params)

    # Initialize problem state
    key, subkey = jax.random.split(key)
    problem_state = bbob_problem.init(subkey)

    def step(carry, _):
        key, state, problem_state = carry
        key, key_ask, key_tell = jax.random.split(key, 3)
        population, state = algo.ask(key_ask, state, params)
        # Eval using BBOB problem
        fitness, problem_state, _ = bbob_problem.eval(
            key_tell, population, problem_state
        )
        state, metrics = algo.tell(key_tell, population, fitness, state, params)
        return (key, state, problem_state), metrics["best_fitness"]

    _, fitness_log = jax.lax.scan(
        step,
        (key, state, problem_state),
        jnp.zeros(num_generations),
    )

    assert fitness_log.shape[0] == num_generations


def test_base_api(
    distribution_based_algorithm_name, key, num_dims, population_size, bbob_problem
):
    """Test the base API methods of distribution-based algorithms."""
    # Get the algorithm class from the name
    AlgorithmClass = distribution_based_algorithms[distribution_based_algorithm_name]

    # Initialize algo
    solution = bbob_problem.sample(key)
    if distribution_based_algorithm_name in ["RandomSearch"]:
        algo = AlgorithmClass(
            population_size=population_size,
            solution=solution,
            sampling_fn=bbob_problem.sample,
        )
    elif distribution_based_algorithm_name in ["SV_CMA_ES", "SV_Open_ES"]:
        num_populations = 2
        algo = AlgorithmClass(
            population_size=population_size,
            num_populations=num_populations,
            solution=solution,
        )
    else:
        algo = AlgorithmClass(population_size=population_size, solution=solution)

    # Use default parameters
    params = algo.default_params

    # Get initial mean
    if distribution_based_algorithm_name in ["SV_CMA_ES", "SV_Open_ES"]:
        key, subkey = jax.random.split(key)
        keys = jax.random.split(subkey, num_populations)
        mean_init = jax.vmap(bbob_problem.sample)(keys)
    else:
        key, subkey = jax.random.split(key)
        mean_init = bbob_problem.sample(subkey)

    # Initialize state
    key, subkey = jax.random.split(key)
    state = algo.init(subkey, mean_init, params)

    # Test get_mean
    mean = algo.get_mean(state)
    if distribution_based_algorithm_name in ["SV_CMA_ES", "SV_Open_ES"]:
        assert mean.shape == (
            num_populations,
            num_dims,
        )
    else:
        assert mean.shape == (num_dims,)

    # Test metrics_fn - create a dummy population and fitness for testing
    key, subkey = jax.random.split(key)
    population = jnp.zeros((population_size, num_dims))
    fitness = jnp.zeros((population_size,))
    metrics = algo.metrics_fn(subkey, population, fitness, state, params)
    assert "best_fitness" in metrics
    assert "best_solution" in metrics


def test_open_es_runs_with_adamw_optimizer(key, population_size, bbob_problem):
    """Open_ES should support optimizers that require the current params."""
    solution = bbob_problem.sample(key)
    algo = Open_ES(
        population_size=population_size,
        solution=solution,
        optimizer=optax.adamw(learning_rate=1e-3, weight_decay=1e-4),
    )
    params = algo.default_params

    key, subkey = jax.random.split(key)
    mean_init = bbob_problem.sample(subkey)

    key, subkey = jax.random.split(key)
    state = algo.init(subkey, mean_init, params)

    key, subkey = jax.random.split(key)
    problem_state = bbob_problem.init(subkey)

    key, key_ask, key_tell = jax.random.split(key, 3)
    population, state = algo.ask(key_ask, state, params)
    fitness, problem_state, _ = bbob_problem.eval(key_tell, population, problem_state)
    state, metrics = algo.tell(key_tell, population, fitness, state, params)

    assert jnp.all(jnp.isfinite(state.mean))
    assert jnp.isfinite(metrics["best_fitness"])


def test_asebo_uses_an_informative_active_subspace(key):
    """ASEBO should retain enough centered gradients to identify its subspace."""
    algo = ASEBO(population_size=8, solution=jnp.zeros(3), subspace_dims=1)
    params = algo.default_params
    state = algo.init(key, jnp.zeros(3), params)

    assert state.grad_subspace.shape == (2, 3)

    state = state.replace(
        generation_counter=2,
        grad_subspace=jnp.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
    )
    _, state = algo.ask(key, state, params)

    assert jnp.allclose(state.UUT, jnp.diag(jnp.array([1.0, 0.0, 0.0])))


def test_asebo_ignores_rank_deficient_gradient_directions(key):
    """ASEBO should not use arbitrary SVD vectors from a rank-deficient archive."""
    algo = ASEBO(population_size=8, solution=jnp.zeros(3), subspace_dims=2)
    params = algo.default_params
    state = algo.init(key, jnp.zeros(3), params).replace(
        generation_counter=3,
        grad_subspace=jnp.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    )

    _, state = algo.ask(key, state, params)

    assert jnp.allclose(state.UUT, jnp.diag(jnp.array([1.0, 0.0, 0.0])))


def test_asebo_remains_finite_after_subspace_activation(key):
    """ASEBO should continue producing finite states after activation."""
    algo = ASEBO(population_size=8, solution=jnp.zeros(3), subspace_dims=1)
    params = algo.default_params
    state = algo.init(key, jnp.zeros(3), params)

    for _ in range(4):
        key, ask_key, tell_key = jax.random.split(key, 3)
        population, state = algo.ask(ask_key, state, params)
        fitness = jnp.sum(population**2, axis=-1)
        state, _ = algo.tell(tell_key, population, fitness, state, params)

        assert jnp.all(jnp.isfinite(population))
        assert jnp.all(jnp.isfinite(state.mean))
        assert jnp.isfinite(state.alpha)


def test_asebo_samples_with_the_configured_standard_deviation(key):
    """ASEBO should scale active-subspace samples by the scheduled std."""

    def std_schedule(generation):
        return jnp.where(generation < 2, 1.0, 0.25)

    algo = ASEBO(
        population_size=8,
        solution=jnp.zeros(3),
        subspace_dims=1,
        std_schedule=std_schedule,
    )
    params = algo.default_params
    state = algo.init(key, jnp.zeros(3), params).replace(
        alpha=0.5,
        generation_counter=2,
        grad_subspace=jnp.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
    )

    population, _ = algo.ask(key, state, params)
    decayed_state = state.replace(std=std_schedule(state.generation_counter))
    decayed_population, _ = algo.ask(key, decayed_state, params)

    assert jnp.all(jnp.isfinite(population))
    assert jnp.allclose(decayed_population, 0.25 * population, rtol=1e-5)


def test_asebo_gradient_archive_is_invariant_to_standard_deviation(key):
    """ASEBO should not reweight archived gradients when std changes."""
    algo = ASEBO(population_size=2, solution=jnp.zeros(2))
    params = algo.default_params

    def estimate_gradient(std):
        state = algo.init(key, jnp.zeros(2), params).replace(std=std)
        population = jnp.array([[std, 0.0], [-std, 0.0]])
        fitness = population[:, 0]
        state = algo._tell(key, population, fitness, state, params)
        return state.grad_subspace[-1]

    assert jnp.allclose(estimate_gradient(1.0), estimate_gradient(0.25))


def test_sv_open_es_runs_with_adamw_optimizer(key, population_size, bbob_problem):
    """SV_Open_ES should pass mean into optimizers that require params (e.g. adamw)."""
    num_populations = 2
    solution = bbob_problem.sample(key)
    algo = SV_Open_ES(
        population_size=population_size,
        num_populations=num_populations,
        solution=solution,
        optimizer=optax.adamw(learning_rate=1e-3, weight_decay=1e-4),
    )
    params = algo.default_params

    key, subkey = jax.random.split(key)
    keys = jax.random.split(subkey, num_populations)
    mean_init = jax.vmap(bbob_problem.sample)(keys)

    key, subkey = jax.random.split(key)
    state = algo.init(subkey, mean_init, params)

    key, subkey = jax.random.split(key)
    problem_state = bbob_problem.init(subkey)

    key, key_ask, key_tell = jax.random.split(key, 3)
    population, state = algo.ask(key_ask, state, params)
    fitness, problem_state, _ = bbob_problem.eval(key_tell, population, problem_state)
    state, metrics = algo.tell(key_tell, population, fitness, state, params)

    assert jnp.all(jnp.isfinite(state.mean))
    assert jnp.all(jnp.isfinite(metrics["best_fitness"]))


def test_xnes_updates_shape_matrix_with_expm_and_preserves_det(key):
    """xNES should initialize B=I, sample with B.T, and update B via expm."""
    algo = xNES(population_size=16, solution=jnp.zeros(3))
    params = algo.default_params.replace(std_init=jnp.asarray(2.0))
    state = algo.init(key, jnp.ones(3), params)

    assert jnp.allclose(state.B, jnp.eye(3))
    assert jnp.isclose(jnp.linalg.det(state.B), 1.0)

    # Asymmetric B checks that _ask uses z @ B.T (matching B @ expm and grad_mean)
    B_asym = jnp.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    ask_state = state.replace(mean=jnp.zeros(3), std=jnp.asarray(1.0), B=B_asym)
    pop_asym, ask_state = algo.ask(key, ask_state, params)
    assert jnp.allclose(pop_asym, ask_state.z @ B_asym.T)

    # Rotated quadratic must induce off-diagonal entries while preserving det(B) == 1
    Q = jnp.array([[10.0, 8.0, 0.0], [8.0, 10.0, 0.0], [0.0, 0.0, 1.0]])
    for _ in range(10):
        key, key_ask, key_tell = jax.random.split(key, 3)
        population, state = algo.ask(key_ask, state, params)
        fitness = jnp.einsum("ni,ij,nj->n", population, Q, population)
        state, _ = algo.tell(key_tell, population, fitness, state, params)

    off_diag = state.B - jnp.diag(jnp.diag(state.B))
    assert jnp.max(jnp.abs(off_diag)) > 1e-3
    assert jnp.isclose(jnp.linalg.det(state.B), 1.0, atol=1e-5)
    eigvals = jnp.linalg.eigvalsh(state.B @ state.B.T)
    assert jnp.all(eigvals > 0.0)


def test_ma_es_update_M_uses_fitness_ranked_weights(key):
    """MA_ES rank-mu update must be permutation-invariant and rank-sensitive."""
    algo = MA_ES(population_size=8, solution=jnp.zeros(4))
    params = algo.default_params.replace(c_1=jnp.asarray(0.0))
    state = algo.init(key, jnp.zeros(4), params)
    pop, state = algo.ask(key, state, params)

    fitness = jnp.arange(8, dtype=jnp.float32)
    perm = jnp.array([5, 2, 7, 0, 4, 1, 6, 3])
    s_orig, _ = algo.tell(key, pop, fitness, state, params)
    s_perm, _ = algo.tell(
        key, pop[perm], fitness[perm], state.replace(z=state.z[perm]), params
    )
    s_rev, _ = algo.tell(key, pop, fitness[::-1], state, params)

    assert jnp.allclose(s_orig.M, s_perm.M, atol=1e-6)
    assert not jnp.allclose(s_orig.M, s_rev.M)
    z_sorted = state.z[::-1]
    z_outer_expected = jnp.einsum("i,ij,ik->jk", params.weights, z_sorted, z_sorted)
    M_expected = jnp.eye(4) + params.c_mu / 2 * (z_outer_expected - jnp.eye(4))
    assert jnp.allclose(s_rev.M, M_expected, atol=1e-6)


def test_lm_ma_es_update_M_uses_fitness_ranked_weights(key):
    """LM_MA_ES direction update must use fitness-ranked weights on z."""
    algo = LM_MA_ES(population_size=8, solution=jnp.zeros(4))
    params = algo.default_params
    state = algo.init(key, jnp.zeros(4), params)
    pop, state = algo.ask(key, state, params)

    fitness = jnp.arange(8, dtype=jnp.float32)
    perm = jnp.array([5, 2, 7, 0, 4, 1, 6, 3])
    s_orig, _ = algo.tell(key, pop, fitness, state, params)
    s_perm, _ = algo.tell(
        key, pop[perm], fitness[perm], state.replace(z=state.z[perm]), params
    )
    s_rev, _ = algo.tell(key, pop, fitness[::-1], state, params)

    assert jnp.allclose(s_orig.M, s_perm.M, atol=1e-6)
    assert not jnp.allclose(s_orig.M, s_rev.M)
    z_w_expected = jnp.dot(params.weights, state.z[::-1])
    M_expected = (
        jnp.sqrt(params.mu_eff * params.c_c * (2 - params.c_c))[:, None] * z_w_expected
    )
    assert jnp.allclose(s_rev.M, M_expected, atol=1e-6)


def test_iamalgam_univariate_sdr_matches_full_and_is_scale_invariant():
    """iAMaLGaM_Univariate SDR must divide by sqrt(C) to match diagonal Full SDR."""
    uni = iAMaLGaM_Univariate(population_size=8, solution=jnp.zeros(2))
    full = iAMaLGaM_Full(population_size=8, solution=jnp.zeros(2))

    imp_mask = jnp.array([True, True, False, False])
    mean = jnp.array([1.0, 2.0])
    elites = jnp.array([[1.1, 2.4], [1.1, 2.4], [0.0, 0.0], [0.0, 0.0]])
    c_diag = jnp.array([0.01, 0.04])  # std = [0.1, 0.2] -> SDR = max(1.0, 2.0) = 2.0

    sdr_uni = uni.standard_deviation_ratio(imp_mask, elites, c_diag, mean)
    sdr_full = full.standard_deviation_ratio(imp_mask, elites, jnp.diag(c_diag), mean)
    assert jnp.isclose(sdr_uni, 2.0)
    assert jnp.isclose(sdr_uni, sdr_full)

    # Scale invariance: scaling offsets by k and variances by k**2 preserves SDR
    k = 10.0
    sdr_scaled = uni.standard_deviation_ratio(
        imp_mask, mean + k * (elites - mean), (k**2) * c_diag, mean
    )
    assert jnp.isclose(sdr_scaled, sdr_uni)


def test_iamalgam_full_sdr_whitens_with_lower_cholesky_factor():
    """iAMaLGaM_Full SDR must express the offset in units of L, where C = L L^T."""
    full = iAMaLGaM_Full(population_size=8, solution=jnp.zeros(2))

    L = jnp.array([[1.0, 0.0], [3.0, 1.0]])
    C = L @ L.T  # correlated covariance, so the lower and upper factors differ
    mean = jnp.array([1.0, 2.0])
    offset = L @ jnp.array([2.0, 1.0])  # two and one standard deviations

    imp_mask = jnp.array([True, True, False, False])
    elites = jnp.stack([mean + offset, mean + offset, mean, mean])

    sdr = full.standard_deviation_ratio(imp_mask, elites, C, mean)
    assert jnp.isclose(sdr, 2.0)

    # Affine invariance: transforming offsets by A and C by A C A^T preserves SDR
    A = jnp.array([[2.0, 0.0], [-1.0, 0.5]])
    sdr_transformed = full.standard_deviation_ratio(
        imp_mask, mean + (elites - mean) @ A.T, A @ C @ A.T, mean
    )
    assert jnp.isclose(sdr_transformed, sdr)


def test_rm_es_success_rule_uses_raw_fitness(key):
    """Rm_ES step size must depend on whether the elite fitness improves."""
    algo = Rm_ES(population_size=8, solution=jnp.zeros(4))
    params = algo.default_params
    state = algo.init(key, jnp.zeros(4), params)
    population = jax.random.normal(key, (8, 4))
    fitness = jnp.arange(8.0)

    state, _ = algo.tell(key, population, fitness, state, params)
    state_better, _ = algo.tell(key, population, fitness - 10.0, state, params)
    state_worse, _ = algo.tell(key, population, fitness + 10.0, state, params)

    # Every elite rank changes by num_elites, so q = 1 and q = -1
    decayed = (1 - params.c_std) * state.cumulative_rank_rate
    rate_better = decayed + params.c_std * (1.0 - params.q_star)
    rate_worse = decayed + params.c_std * (-1.0 - params.q_star)
    assert jnp.isclose(state_better.std, state.std * jnp.exp(rate_better))
    assert jnp.isclose(state_worse.std, state.std * jnp.exp(rate_worse))


def test_rm_es_samples_along_evolution_path(key):
    """Rm_ES population covariance must be (1 - c_1) * I + c_1 * p p^T."""
    algo = Rm_ES(population_size=50_000, solution=jnp.zeros(3))
    params = algo.default_params
    state = algo.init(key, jnp.zeros(3), params)
    p = jnp.array([4.0, -2.0, 0.0])
    state = state.replace(P=p[None, :])

    population, _ = algo.ask(key, state, params)
    expected = (1 - params.c_1) * jnp.eye(3) + params.c_1 * jnp.outer(p, p)
    assert jnp.allclose(jnp.cov(population.T), expected, atol=0.05)


def test_cr_fm_nes_c1_is_non_negative_in_low_dimensions():
    """CR_FM_NES rank-one learning rate c1 must be non-negative for all dims."""
    for num_dims in range(1, 8):
        algo = CR_FM_NES(population_size=10, solution=jnp.zeros(num_dims))
        params = algo.default_params
        assert params.c1 >= 0.0
        if num_dims <= 5:
            assert jnp.isclose(params.c1, 0.0)
        else:
            assert params.c1 > 0.0


def test_cr_fm_nes_low_dim_rank_one_update_does_not_invert_evolution_path(key):
    """Low-dimensional CR_FM_NES must not apply a negative c1 weight to p_c."""
    algo = CR_FM_NES(population_size=10, solution=jnp.zeros(2))
    params = algo.default_params
    state = algo.init(key, jnp.zeros(2), params)

    # Symmetric v=(1, 1) and zero population steps leave p_c=(1-c_c, 0) as the
    # sole anisotropic vector in exY, isolating the rank-one update along e_0.
    state = state.replace(v=jnp.array([1.0, 1.0]), p_c=jnp.array([1.0, 0.0]))
    population = jnp.zeros((algo.population_size, 2))
    fitness = jnp.arange(algo.population_size, dtype=jnp.float32)

    next_state, _ = algo.tell(key, population, fitness, state, params)
    assert jnp.allclose(next_state.v[0], next_state.v[1])
    assert jnp.allclose(next_state.D[0], next_state.D[1])

    # A negative c1 would tilt v away from p_c and shrink D[0] relative to D[1].
    inverted_state, _ = algo.tell(
        key,
        population,
        fitness,
        state,
        params.replace(c1=jnp.asarray(-0.05)),
    )
    assert inverted_state.v[0] < inverted_state.v[1]
    assert inverted_state.D[0] < inverted_state.D[1]
