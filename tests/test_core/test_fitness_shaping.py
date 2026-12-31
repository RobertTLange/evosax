"""Tests for fitness shaping functions."""

import jax
import jax.numpy as jnp
import pytest
from evosax.core.fitness_shaping import (
    add_weight_decay,
    centered_rank_fitness_shaping_fn,
    identity_fitness_shaping_fn,
    normalize,
    normalize_fitness_shaping_fn,
    standardize_fitness_shaping_fn,
    weights_fitness_shaping_fn,
)


def test_normalize():
    """Test the normalize function."""
    # Test with 1D array
    a = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
    normalized = normalize(a)
    assert jnp.allclose(normalized, jnp.array([-1.0, -0.5, 0.0, 0.5, 1.0]))

    # Test with 2D array
    a = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    normalized = normalize(a, axis=1)
    expected = jnp.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
    assert jnp.allclose(normalized, expected)

    # Test with custom min/max values
    a = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
    normalized = normalize(a, minval=0.0, maxval=1.0)
    assert jnp.allclose(normalized, jnp.array([0.0, 0.25, 0.5, 0.75, 1.0]))

    # Test with all equal values
    a = jnp.array([2.0, 2.0, 2.0])
    normalized = normalize(a)
    assert jnp.allclose(normalized, jnp.array([0.0, 0.0, 0.0]))


@pytest.mark.parametrize("axis", [0, 1])
def test_normalize_constant_slice_in_mixed_batch(axis):
    """A constant slice maps to the midpoint independently of other slices."""
    values = jnp.array([[2.0, 2.0, 2.0], [1.0, 2.0, 3.0]])
    expected = jnp.array([[3.0, 3.0, 3.0], [2.0, 3.0, 4.0]])
    if axis == 0:
        values = values.T
        expected = expected.T

    def normalize_batch(values):
        return normalize(values, axis=axis, minval=2.0, maxval=4.0)

    assert jnp.allclose(normalize_batch(values), expected)
    assert jnp.allclose(jax.jit(normalize_batch)(values), expected)


def test_add_weight_decay():
    """Test the add_weight_decay function."""

    # Create a simple fitness shaping function for testing
    def test_fitness_fn(population, fitness, state, params):
        return fitness

    # Create a wrapped function with weight decay
    weight_decay = 0.1
    wrapped_fn = add_weight_decay(test_fitness_fn, weight_decay=weight_decay)

    # Test the wrapped function
    population = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    fitness = jnp.array([0.5, 1.0])
    state = None
    params = None

    # Calculate expected result
    l2_penalty = weight_decay * jnp.sum(jnp.square(population), axis=-1)
    expected = fitness + l2_penalty

    result = wrapped_fn(population, fitness, state, params)
    assert jnp.allclose(result, expected)


def test_identity_fitness_shaping_fn():
    """Test the identity fitness shaping function."""
    population = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    fitness = jnp.array([0.5, 1.0])
    state = None
    params = None

    result = identity_fitness_shaping_fn(population, fitness, state, params)
    assert jnp.array_equal(result, fitness)


def test_standardize_fitness_shaping_fn():
    """Test the standardize fitness shaping function."""
    population = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    fitness = jnp.array([0.5, 1.5])
    state = None
    params = None

    result = standardize_fitness_shaping_fn(population, fitness, state, params)
    expected = jax.nn.standardize(fitness, epsilon=1e-8)
    assert jnp.allclose(result, expected)

    # Test with NaN values
    fitness_with_nan = jnp.array([0.5, jnp.nan])
    result = standardize_fitness_shaping_fn(population, fitness_with_nan, state, params)
    # The standardize function should handle NaNs correctly
    assert jnp.isnan(result[1])
    assert not jnp.isnan(result[0])


@pytest.mark.parametrize(
    "dtype,offset", [(jnp.float16, 1024), (jnp.bfloat16, 128), (jnp.float32, 10_000)]
)
def test_standardize_preserves_small_spreads_with_large_offsets(dtype, offset):
    """Two distinct scores have opposite unit deviations even with a large offset."""
    scores = jnp.array([[0, 1, jnp.nan], [-1, 1, jnp.nan], [0, 0, 0]], dtype=dtype)
    batch = scores + jnp.array([offset, -offset, offset], dtype=dtype)[:, None]
    expected = jnp.array([[-1, 1, jnp.nan], [-1, 1, jnp.nan], [0, 0, 0]], dtype=dtype)

    def shape_fitness(values):
        return standardize_fitness_shaping_fn(None, values, None, None)

    for result in (shape_fitness(batch), jax.jit(shape_fitness)(batch)):
        assert result.dtype == dtype
        assert jnp.allclose(result, expected, equal_nan=True)


def test_normalize_fitness_shaping_fn():
    """Test the normalize fitness shaping function."""
    population = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    fitness = jnp.array([0.5, 1.5])
    state = None
    params = None

    result = normalize_fitness_shaping_fn(population, fitness, state, params)
    expected = normalize(fitness)
    assert jnp.allclose(result, expected)


def test_centered_rank_fitness_shaping_fn():
    """Test the centered rank fitness shaping function."""
    population = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    fitness = jnp.array([3.0, 1.0, 2.0])  # Ranks would be [2, 0, 1]
    state = None
    params = None

    result = centered_rank_fitness_shaping_fn(population, fitness, state, params)
    expected = jnp.array([0.5, -0.5, 0.0])
    assert jnp.allclose(result, expected)


def test_centered_rank_fitness_shaping_ranks_nan_worst():
    """Failed evaluations must not outrank finite fitness values."""
    fitness = jnp.array([jnp.nan, 0.0])

    result = centered_rank_fitness_shaping_fn(None, fitness, None, None)

    assert jnp.array_equal(result, jnp.array([0.5, -0.5]))

    fitness = jnp.array([0.0, jnp.nan, jnp.nan])
    result = centered_rank_fitness_shaping_fn(None, fitness, None, None)

    assert jnp.array_equal(result, jnp.array([-0.5, 0.25, 0.25]))

    fitness = jnp.full(3, jnp.nan)
    result = centered_rank_fitness_shaping_fn(None, fitness, None, None)

    assert jnp.array_equal(result, jnp.zeros(3))


def test_weights_fitness_shaping_fn():
    """Test the weights fitness shaping function."""
    population = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    fitness = jnp.array([3.0, 1.0, 2.0])  # Ranks would be [2, 0, 1]
    state = None

    # Create params with weights
    class Params:
        def __init__(self, weights):
            self.weights = weights

    weights = jnp.array([0.1, 0.2, 0.3])
    params = Params(weights)

    result = weights_fitness_shaping_fn(population, fitness, state, params)
    # Expected: weights[ranks] = weights[[2, 0, 1]] = [0.3, 0.1, 0.2]
    expected = jnp.array([0.3, 0.1, 0.2])
    assert jnp.allclose(result, expected)


def test_weights_fitness_shaping_ranks_nan_worst():
    """Failed evaluations must not outrank finite fitness values."""

    class Params:
        weights = jnp.array([1.0, -1.0])

    fitness = jnp.array([jnp.nan, 0.0])

    result = weights_fitness_shaping_fn(None, fitness, None, Params())

    assert jnp.array_equal(result, jnp.array([-1.0, 1.0]))

    class ThreeWeightsParams:
        weights = jnp.array([1.0, 0.0, -1.0])

    fitness = jnp.array([0.0, jnp.nan, jnp.nan])
    result = weights_fitness_shaping_fn(None, fitness, None, ThreeWeightsParams())

    assert jnp.array_equal(result, jnp.array([1.0, 0.0, 0.0]))

    fitness = jnp.full(3, jnp.nan)
    result = weights_fitness_shaping_fn(None, fitness, None, ThreeWeightsParams())

    assert jnp.array_equal(result, jnp.zeros(3))


def test_normalize_preserves_differences_after_fitness_offset():
    """Adding a common cost must not turn distinct scores into a tie."""
    scores = jnp.array([0.0, 1.0, 2.0])
    offsets = jnp.array([0.0, 1_000_000.0, -1_000_000.0])
    batch = scores + offsets[:, None]
    expected = jnp.broadcast_to(jnp.array([-1.0, 0.0, 1.0]), batch.shape)

    def shape_fitness(values):
        return normalize_fitness_shaping_fn(None, values, None, None)

    assert jnp.allclose(shape_fitness(batch), expected)
    assert jnp.allclose(jax.jit(shape_fitness)(batch), expected)


def test_normalize_constant_slice_has_finite_zero_gradient():
    """The unused linear branch should not divide by zero during autodiff."""
    values = jnp.array([[3.0, 3.0, 3.0], [1.0, 2.0, 3.0]])

    def loss(x):
        return normalize(x, axis=-1)[:, 1].sum()

    gradient = jax.jit(jax.grad(loss))(values)
    assert jnp.allclose(gradient[0], jnp.zeros(3))
    assert jnp.allclose(gradient[1], jnp.array([-0.5, 1.0, -0.5]))
