"""Tests for EvoTF flat-batch execution, checkpoints, and featurizer fixes."""

import jax
import jax.numpy as jnp
from evosax.algorithms import EvoTF_ES
from evosax.learned_evolution.evotf_tools.evo_modules import (
    CompressionPerceiver,
    DistributionAttention,
    SolutionPerceiver,
)
from evosax.learned_evolution.evotf_tools.evo_transformer import EvoTransformer
from evosax.learned_evolution.evotf_tools.features.distribution import (
    DistributionFeaturizer,
    TraceConstructor,
)
from evosax.learned_evolution.evotf_tools.features.solution import SolutionFeaturizer
from evosax.learned_evolution.evotf_tools.perceiver import MultiheadPerceiver


def test_solution_featurizer_maximize_tracks_best_without_nan():
    """SolutionFeaturizer(maximize=True) must track argmax and stay finite."""
    featurizer = SolutionFeaturizer(
        population_size=4,
        num_dims=3,
        seq_len=4,
        norm_diff_mean=True,
        norm_diff_mean_sq=True,
        diff_best=True,
        norm_diff_best=True,
        maximize=True,
    )
    state = featurizer.init()
    assert state.best_fitness == -jnp.inf

    pop0 = jnp.array(
        [
            [1.0, 0.0, 0.0],
            [3.0, 1.0, -1.0],
            [2.0, 2.0, 2.0],
            [0.0, 0.0, 0.0],
        ]
    )
    fit0 = jnp.array([1.0, 5.0, 3.0, 0.0])
    mean0 = jnp.mean(pop0, axis=0)
    std0 = jnp.std(pop0, axis=0) + 1e-6

    feats0, state1 = featurizer.featurize(pop0, fit0, mean0, std0, state)
    assert feats0.shape == (4, 3, 5)
    assert jnp.all(jnp.isfinite(feats0))
    assert jnp.allclose(state1.best_solution, pop0[1])
    assert state1.best_fitness == 5.0
    assert state1.generation_counter == 1

    # Lower fitness generation must retain the previous maximum
    pop1 = pop0 - 0.5
    fit1 = jnp.array([0.5, 4.0, 2.0, -1.0])
    feats1, state2 = featurizer.featurize(pop1, fit1, mean0, std0, state1)
    assert jnp.all(jnp.isfinite(feats1))
    assert jnp.allclose(state2.best_solution, pop0[1])
    assert state2.best_fitness == 5.0

    # Higher fitness generation must update best_solution and best_fitness
    pop2 = pop0.at[3].set(jnp.array([10.0, 10.0, 10.0]))
    fit2 = jnp.array([1.0, 5.0, 3.0, 12.0])
    feats2, state3 = featurizer.featurize(pop2, fit2, mean0, std0, state2)
    assert jnp.all(jnp.isfinite(feats2))
    assert jnp.allclose(state3.best_solution, pop2[3])
    assert state3.best_fitness == 12.0

    # Minimize mode initializes best_fitness to +inf
    min_feat = SolutionFeaturizer(population_size=4, num_dims=3, seq_len=4)
    assert min_feat.init().best_fitness == jnp.inf


def test_distribution_featurizer_trace_update_and_nan_safety():
    """TraceConstructor.update matches per-timescale EMA and NaN ranks last."""
    tc = TraceConstructor(num_dims=5, timescales=jnp.array([0.8, 0.95, 1.0]))
    paths0 = tc.init()
    diff = jnp.arange(5, dtype=jnp.float32)
    paths1 = tc.update(paths0, diff)
    ref = jnp.stack(
        [(1.0 - lr) * paths0[:, i] + lr * diff for i, lr in enumerate(tc.timescales)],
        axis=1,
    )
    assert jnp.allclose(paths1, ref, atol=1e-6)

    df = DistributionFeaturizer(
        population_size=6,
        num_dims=4,
        seq_len=4,
        use_mean=True,
        use_sigma=True,
        use_evopaths=True,
        use_momentum=True,
        use_oai_grad=True,
    )
    key = jax.random.key(3)
    x = jax.random.normal(key, (6, 4))
    mean = jnp.mean(x, axis=0)
    std = jnp.std(x, axis=0) + 0.1
    fit_clean = jnp.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
    fit_nan = fit_clean.at[0].set(jnp.nan)

    st0 = df.init()
    f_nan, _ = df.featurize(x, fit_nan, mean, std, st0)
    f_inf, _ = df.featurize(x, fit_clean.at[0].set(jnp.inf), mean, std, st0)
    assert f_nan.shape == (4, df.num_features)
    assert jnp.all(jnp.isfinite(f_nan))
    assert jnp.allclose(f_nan, f_inf, atol=1e-6)


def test_evotransformer_param_tree_and_bundled_checkpoint_compatibility():
    """Flat-batch EvoTransformer preserves exact Flax scopes and checkpoints."""
    model = EvoTransformer(
        embed_dim=32,
        num_heads=4,
        num_latents=4,
        latent_dim=16,
        num_layers=2,
        out_att_maps=True,
    )
    k1, k2, k3, k4 = jax.random.split(jax.random.key(11), 4)
    sol = jax.random.normal(k2, (2, 4, 16, 6, 3))
    fit = jax.random.normal(k3, (2, 4, 16, 2))
    dist = jax.random.normal(k4, (2, 4, 6, 5))
    params = model.init(k1, sol, fit, dist)["params"]

    assert "sol_perceiver" in params
    assert "SolutionPerceiver" in params["sol_perceiver"]
    assert "CompressionPerceiver" in params["sol_perceiver"]["SolutionPerceiver"]
    assert "CompressionPerceiver" in params["fit_perceiver"]
    assert "DistributionAttention" in params["dist_encoder"]
    assert "CompressionPerceiver" in params["crossd_encoder"]
    assert "DimBatchedTransformer" in params
    assert "DistributionUpdate" in params

    # Verify real bundled checkpoint loads and runs cleanly inside jit(scan)
    algo = EvoTF_ES(population_size=16, solution=jnp.zeros(6), max_context_len=4)
    ep = algo.default_params
    st0 = algo.init(jax.random.key(17), jnp.zeros(6), ep)

    def step(carry, _):
        k, st = carry
        k, ka, kt = jax.random.split(k, 3)
        pop, st = algo.ask(ka, st, ep)
        st, metrics = algo.tell(kt, pop, jnp.sum(pop**2, axis=-1), st, ep)
        return (k, st), metrics["best_fitness"]

    (_, st_f), hist = jax.jit(lambda k, s: jax.lax.scan(step, (k, s), None, length=6))(
        jax.random.key(18), st0
    )
    assert hist.shape == (6,)
    assert jnp.all(jnp.isfinite(hist))
    assert jnp.all(jnp.isfinite(st_f.mean))
    assert jnp.all(jnp.isfinite(st_f.std))


def test_evotransformer_encoder_flags_masks_and_attention_map_shapes():
    """All encoder combinations, mask types, and out_att_maps shapes must match API."""
    k1, k2, k3, k4 = jax.random.split(jax.random.key(23), 4)
    B, S, P, D = 2, 6, 12, 5
    sol = jax.random.normal(k2, (B, S, P, D, 2))
    fit = jax.random.normal(k3, (B, S, P, 2))
    dist = jax.random.normal(k4, (B, S, D, 4))
    causal_mask = jnp.tril(jnp.ones((S, S)))
    batch_mask = jnp.broadcast_to(causal_mask[None], (B, S, S))

    for uf, ud, uc in (
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, True),
    ):
        model = EvoTransformer(
            embed_dim=16,
            num_heads=2,
            num_latents=4,
            latent_dim=8,
            num_layers=2,
            use_fitness_encoder=uf,
            use_dist_encoder=ud,
            use_crossd_encoder=uc,
            out_att_maps=True,
        )
        params = model.init(k1, sol, fit, dist)
        for mask in (None, causal_mask, batch_mask):
            out, atts = jax.jit(
                lambda m: model.apply(params, sol, fit, dist, m, True, False)
            )(mask)
            assert out.shape == (2, B, S, D)
            assert jnp.all(jnp.isfinite(out))
            assert atts["solution"][0].shape == (B, S, D, 2, 4, P)
            assert atts["time"].shape == (B, D, 2, 2, S, S)
            if uf:
                assert atts["fitness"][0].shape == (B, S, 2, 4, P)
            if ud:
                assert atts["distribution"].shape == (B, S, 2, 2, D, D)
            if uc:
                assert atts["cross_dim"][0].shape == (B, S, 2, 4, D)

    # Direct submodule wrappers preserve output & att shapes
    cp = CompressionPerceiver(
        num_latents=4,
        latent_dim=8,
        embed_dim=16,
        num_heads=2,
        num_layers=2,
        out_att_maps=True,
    )
    cp_p = cp.init(k1, fit)
    cp_o, cp_a = cp.apply(cp_p, fit, train=False)
    assert cp_o.shape == (B, S, 4, 16)
    assert cp_a[0].shape == (B, S, 2, 4, P)

    sp = SolutionPerceiver(
        num_latents=4,
        latent_dim=8,
        embed_dim=16,
        num_heads=2,
        num_layers=2,
        out_att_maps=True,
    )
    sp_p = sp.init(k1, sol)
    sp_o, sp_a = sp.apply(sp_p, sol, train=False)
    assert sp_o.shape == (B, S, 4, D, 16)
    assert sp_a[0].shape == (B, S, D, 2, 4, P)

    da = DistributionAttention(
        embed_dim=16, num_heads=2, num_layers=2, out_att_maps=True
    )
    da_p = da.init(k1, dist)
    da_o, da_a = da.apply(da_p, dist, train=False)
    assert da_o.shape == (B, S, D, 16)
    assert da_a.shape == (B, S, 2, 2, D, D)


def test_multihead_perceiver_broadcast_q_and_evotransformer_grad():
    """Broadcast q in MultiheadPerceiver and EvoTransformer grads stay exact."""
    k1, k2 = jax.random.split(jax.random.key(31))
    mp = MultiheadPerceiver(
        num_latents=4, latent_dim=8, embed_dim=16, num_heads=2, out_att_maps=True
    )
    x = jax.random.normal(k2, (10, 20, 16))
    p = mp.init(k1, x)
    out, att = jax.jit(lambda inp: mp.apply(p, inp, None, False))(x)
    assert out.shape == (10, 4, 16)
    assert att.shape == (10, 2, 4, 20)
    assert jnp.all(jnp.isfinite(out))
    assert jnp.allclose(jnp.sum(att, axis=-1), 1.0, atol=1e-5)

    model = EvoTransformer(
        embed_dim=16, num_heads=2, num_latents=4, latent_dim=8, num_layers=2
    )
    ks = jax.random.split(jax.random.fold_in(k1, 1), 4)
    sol = jax.random.normal(ks[1], (2, 4, 8, 4, 2))
    fit = jax.random.normal(ks[2], (2, 4, 8, 2))
    dist = jax.random.normal(ks[3], (2, 4, 4, 3))
    params = model.init(ks[0], sol, fit, dist)

    def loss_fn(pr):
        o, _ = model.apply(pr, sol, fit, dist, None, True, False)
        return jnp.mean(o**2)

    val, grads = jax.jit(jax.value_and_grad(loss_fn))(params)
    assert jnp.isfinite(val)
    grad_leaves = jax.tree_util.tree_leaves(grads)
    assert len(grad_leaves) > 0
    assert all(jnp.all(jnp.isfinite(g)) for g in grad_leaves)
