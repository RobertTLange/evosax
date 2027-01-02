"""Diffusion Evolution (Zhang et al., 2024).

[1] https://arxiv.org/abs/2410.02543
Note: This implementation is based on the reference implementation https://github.com/openai/diffusion-evolution.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import struct

from evosax.core.fitness_shaping import identity_fitness_shaping_fn
from evosax.types import Fitness, Population, Solution

from .base import (
    Params as BaseParams,
    PopulationBasedAlgorithm,
    State as BaseState,
    metrics_fn,
)


@struct.dataclass
class State(BaseState):
    population: Population
    fitness: Fitness
    std: float | jax.Array
    latent_projection: jax.Array


@struct.dataclass
class Params(BaseParams):
    std_m: float
    scale_factor: float
    alphas: jax.Array


def ddim_schedule(num_step: int) -> jax.Array:
    """Generate the DDIM alpha schedule.

    Args:
        num_step: Number of entries of the schedule.

    Returns:
        Array of `num_step` alphas, decreasing from close to 1 to close to 0.
    """
    eps = 1e-4
    power = 1.0
    alphas = jnp.linspace(1 - eps, eps ** (2 / power), num_step) ** power
    return alphas


def cosine_schedule(num_step: int) -> jax.Array:
    """Generate the cosine alpha schedule.

    Args:
        num_step: Number of entries of the schedule.

    Returns:
        Array of `num_step` alphas, decreasing from close to 1 to close to 0.
    """
    eps = 1e-3
    alphas = jnp.cos(jnp.linspace(0, jnp.pi, num_step)) + 1
    alphas = alphas / 2
    alphas = (alphas + eps) * (1 - eps) / (1 + eps)
    return alphas


def ddpm_schedule(num_step: int) -> jax.Array:
    """Generate the DDPM alpha schedule.

    Args:
        num_step: Number of entries of the schedule.

    Returns:
        Array of `num_step` alphas, decreasing from close to 1 to close to 0.
    """
    eps = 1e-4
    beta = ((num_step**2) * jnp.log(1 / (1 - eps)) + jnp.log(eps)) / (num_step - 1)
    gamma = (
        -num_step * (num_step * jnp.log(1 / (1 - eps)) + jnp.log(eps)) / (num_step - 1)
    )
    t = jnp.linspace(1.0 / num_step, 1.0, num_step)
    alphas = jnp.exp(-beta * t - gamma * t**2)
    return alphas


def fitness_mapping_energy(fitness: Fitness, temperature: float = 1.0) -> jax.Array:
    """Map fitness to unnormalized Boltzmann weights.

    Computes `exp(-fitness / temperature)` up to a constant factor, so a lower
    fitness gives a higher weight. Non-finite entries (`NaN`, `+inf`, `-inf`)
    are assigned zero weight whenever at least one finite fitness exists.

    Args:
        fitness: Fitness values. Lower is better.
        temperature: Temperature dividing the fitness.

    Returns:
        Non-negative weights with the same shape as `fitness`.
    """
    finite_mask = jnp.isfinite(fitness)
    safe_fitness = jnp.where(finite_mask, fitness, 0.0)
    scaled = -safe_fitness / temperature
    has_finite = jnp.any(finite_mask)
    max_val = jnp.max(jnp.where(finite_mask, scaled, -jnp.inf))
    max_val = jnp.where(has_finite, max_val, 0.0)
    shifted = jnp.where(finite_mask, scaled - max_val + 5.0, -jnp.inf)
    return jnp.exp(jnp.where(has_finite, shifted, 0.0))


class DiffusionEvolution(PopulationBasedAlgorithm):
    """Diffusion Evolution.

    Treats the generations as the steps of a reverse diffusion process. `ask` maps
    the stored fitness to weights with `fitness_mapping`, estimates a denoised
    target for every member as a weighted average of the stored population and
    moves the members towards it with a DDIM step from `params.alphas`. `tell`
    replaces the stored population and fitness with the evaluated candidates.

    Args:
        population_size: Number of candidate solutions sampled and evaluated per
            generation.
        solution: Example solution PyTree. Only its structure and leaf shapes are
            used: they set the number of search dimensions and how flat search
            vectors are unravelled into the PyTrees returned by `ask`.
        num_generations: Number of entries of the alpha schedule stored in the
            default params. `ask` reads the entries at `generation_counter` and
            `generation_counter + 1`.
        fitness_mapping: Function mapping the stored fitness to non-negative
            weights, where a higher weight marks a better member.
        alpha_schedule: Function called as `alpha_schedule(num_step=...)` that
            returns the array of alphas, e.g. `cosine_schedule`, `ddim_schedule`
            or `ddpm_schedule`. Its output is reversed before it is stored in the
            default params.
        num_latent_dims: If given, `init` draws a random Gaussian matrix that
            projects the population to this many dimensions; the distances
            between members that enter the weighted average are computed in that
            latent space. If None, distances are computed in the search space.
        fitness_shaping_fn: Function
            `(population, fitness, state, params) -> shaped_fitness` applied to
            the raw fitness in `tell` before the algorithm update. See
            `evosax.core.fitness_shaping`.
        metrics_fn: Function `(key, population, fitness, state, params) -> metrics`
            evaluated in `tell`; its output is returned alongside the new state.

    References:
        - [Zhang et al. (2024)](https://arxiv.org/abs/2410.02543)
        - [Reference implementation](https://github.com/openai/diffusion-evolution)
    """

    def __init__(
        self,
        population_size: int,
        solution: Solution,
        num_generations: int = 128,
        fitness_mapping: Callable = fitness_mapping_energy,
        alpha_schedule: Callable = cosine_schedule,
        num_latent_dims: int | None = None,
        fitness_shaping_fn: Callable = identity_fitness_shaping_fn,
        metrics_fn: Callable = metrics_fn,
    ):
        super().__init__(population_size, solution, fitness_shaping_fn, metrics_fn)

        self.num_generations = num_generations
        self.num_latent_dims = num_latent_dims
        self.fitness_mapping = fitness_mapping
        self.alpha_schedule = alpha_schedule

    @property
    def _default_params(self) -> Params:
        alphas = self.alpha_schedule(num_step=self.num_generations)
        alphas = alphas[::-1]  # reverse alpha_t (from t=T to t=0)

        return Params(
            std_m=1.0,
            scale_factor=1.0,
            alphas=alphas,
        )

    def _init(self, key: jax.Array, params: Params) -> State:
        # Generate projection matrix if num_latent_dims provided
        if self.num_latent_dims is not None:
            latent_projection = jax.random.normal(
                key, (self.num_dims, self.num_latent_dims)
            ) / jnp.sqrt(self.num_dims)  # Not in line with Linderstrauss lemma
        else:
            latent_projection = jnp.eye(self.num_dims)

        state = State(
            population=jnp.full((self.population_size, self.num_dims), jnp.nan),
            fitness=jnp.full((self.population_size,), jnp.inf),
            std=params.std_m,
            latent_projection=latent_projection,
            best_solution=jnp.full((self.num_dims,), jnp.nan),
            best_fitness=jnp.inf,
            generation_counter=0,
        )
        return state

    def _ask(
        self,
        key: jax.Array,
        state: State,
        params: Params,
    ) -> tuple[Population, State]:
        fitness = self.fitness_mapping(state.fitness)

        # Project population to latent space
        population = state.population / params.scale_factor
        population_latent = population @ state.latent_projection

        # Get alpha_t and alpha_{t-1}
        alpha_t = params.alphas[state.generation_counter]
        alpha_tm1 = params.alphas[state.generation_counter + 1]

        # Estimate the original point x_0
        x_0_hat = estimate_x_0(
            population,
            population_latent,
            fitness,
            alpha_t,
        )

        # Compute x_{t-1}
        population = ddim_step(
            key,
            population,
            x_0_hat,
            alpha_t,
            alpha_tm1,
            state.std,
        )

        # Scale population
        population = params.scale_factor * population
        return population, state

    def _tell(
        self,
        key: jax.Array,
        population: Population,
        fitness: Fitness,
        state: State,
        params: Params,
    ) -> State:
        # Update population and fitness
        return state.replace(population=population, fitness=fitness)


def estimate_x_0(
    population: Population,
    population_latent: Population,
    fitness: Fitness,
    alpha: jax.Array,
) -> jax.Array:
    """Estimate the initial point x_0 via BLAS GEMM and log-space normalization."""
    sqrt_alpha = jnp.sqrt(alpha)
    one_minus_alpha = 1.0 - alpha
    inv_two_var = 0.5 / jnp.maximum(
        one_minus_alpha, jnp.asarray(1e-12, dtype=alpha.dtype)
    )

    # Midpoint-shift both point sets by (1 + sqrt(alpha)) / 2 * mean(z) so
    # ||u_i - v_j||^2 == ||z_i - sqrt(alpha) * z_j||^2 without catastrophic
    # cancellation when alpha is close to 1 and population has a large offset.
    z_mean = jnp.mean(population_latent, axis=0)
    z_centered = population_latent - z_mean
    half_shift = 0.5 * (1.0 - sqrt_alpha) * z_mean
    u = z_centered + half_shift
    v = sqrt_alpha * z_centered - half_shift

    dist_sq = jnp.maximum(
        0.0,
        jnp.sum(u * u, axis=-1)[:, None]
        + jnp.sum(v * v, axis=-1)[None, :]
        - 2.0 * (u @ v.T),
    )

    pos = fitness > 0.0
    safe_fitness = jnp.where(pos, fitness, 1.0)
    log_fitness = jnp.where(pos, jnp.log(safe_fitness), -jnp.inf)
    log_weights = log_fitness[None, :] - inv_two_var * dist_sq

    has_pos = jnp.any(pos)
    safe_log_weights = jnp.where(has_pos, log_weights, 0.0)
    weights = jax.nn.softmax(safe_log_weights, axis=-1)
    return jnp.where(has_pos, weights @ population, 0.0)


def gaussian_prob(x, mean, std):
    """Multivariate normal probability distribution function without normalization."""
    dist = jnp.linalg.norm(x - mean, axis=-1)
    return jnp.exp(-0.5 * (dist / std) ** 2)


def ddim_step(key, x_t, x_0, alpha_t, alpha_tm1, std_m):
    """One step of the DDIM algorithm."""
    std_t = ddim_std(std_m, alpha_t, alpha_tm1)
    eps = (x_t - jnp.sqrt(alpha_t) * x_0) / jnp.sqrt(1.0 - alpha_t)
    x_tm1 = (
        jnp.sqrt(alpha_tm1) * x_0
        + jnp.sqrt(1 - alpha_tm1 - std_t**2) * eps
        + std_t * jax.random.normal(key, x_0.shape)
    )
    return x_tm1


def ddim_std(
    std_m: float | jax.Array,
    alpha_t: float | jax.Array,
    alpha_tm1: float | jax.Array,
) -> jax.Array:
    """Compute the default std for the DDIM algorithm."""
    return std_m * jnp.sqrt((1 - alpha_tm1) / (1 - alpha_t) * (1 - alpha_t / alpha_tm1))
