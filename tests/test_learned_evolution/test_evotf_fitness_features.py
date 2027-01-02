"""Tests for EvoTF fitness feature extraction."""

import jax
import jax.numpy as jnp
from evosax.learned_evolution.evotf_tools.features.fitness import FitnessFeaturizer


def test_fitness_featurizer_maximize_tracks_best_and_improvements():
    """FitnessFeaturizer with maximize=True must track the running maximum."""
    featurizer = FitnessFeaturizer(
        population_size=4,
        num_dims=2,
        seq_len=4,
        improved_best=True,
        norm_diff_best=True,
        maximize=True,
    )
    baseline = FitnessFeaturizer(
        population_size=4,
        num_dims=2,
        seq_len=4,
        improved_best=True,
        norm_diff_best=True,
        maximize=False,
    )

    pop = jnp.zeros((4, 2))
    state = featurizer.init()
    base_state = baseline.init()
    assert jnp.isneginf(state.best_fitness)

    # Gen 0: best raw fitness is 5.0 at index 1.
    fit_0 = jnp.array([1.0, 5.0, 2.0, 3.0])
    feat_0, state = featurizer.featurize(pop, fit_0, state)
    base_feat_0, base_state = baseline.featurize(pop, -fit_0, base_state)

    assert jnp.isclose(state.best_fitness, 5.0)
    assert jnp.allclose(feat_0, base_feat_0)
    assert jnp.allclose(feat_0[:, 1], 1.0)  # improved_best (all beat -inf)
    assert jnp.allclose(feat_0[:, 2], -1.0)  # norm_diff_best (no finite prior best)

    # Gen 1: index 2 improves to 10.0; others remain below 5.0.
    fit_1 = jnp.array([1.0, 4.0, 10.0, 3.0])
    feat_1, state = featurizer.featurize(pop, fit_1, state)
    base_feat_1, base_state = baseline.featurize(pop, -fit_1, base_state)

    assert jnp.isclose(state.best_fitness, 10.0)
    assert jnp.allclose(feat_1, base_feat_1)
    assert jnp.allclose(feat_1[:, 1], jnp.array([0.0, 0.0, 1.0, 0.0]))

    # Gen 2: no member exceeds 10.0, so best_fitness and improved_best stay flat.
    fit_2 = jnp.array([2.0, 8.0, 10.0, 6.0])
    feat_2, state = featurizer.featurize(pop, fit_2, state)
    base_feat_2, base_state = baseline.featurize(pop, -fit_2, base_state)

    assert jnp.isclose(state.best_fitness, 10.0)
    assert jnp.allclose(feat_2, base_feat_2)
    assert jnp.allclose(feat_2[:, 1], 0.0)


def test_fitness_featurizer_maximize_works_inside_jit():
    """FitnessFeaturizer(maximize=True) must remain JIT-compilable."""
    featurizer = FitnessFeaturizer(
        population_size=3,
        num_dims=1,
        seq_len=2,
        improved_best=True,
        maximize=True,
    )
    state = jax.jit(featurizer.init)()
    pop = jnp.zeros((3, 1))
    _, state = jax.jit(featurizer.featurize)(pop, jnp.array([1.0, 4.0, 2.0]), state)
    assert jnp.isclose(state.best_fitness, 4.0)
