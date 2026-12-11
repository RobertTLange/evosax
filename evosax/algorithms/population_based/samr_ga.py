"""Self-Adaptation Mutation Rate Genetic Algorithm."""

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
    std: jax.Array


@struct.dataclass
class Params(BaseParams):
    std_init: float
    std_min: float
    std_max: float
    std_meta: float
    std_best_limit: float


class SAMR_GA(PopulationBasedAlgorithm):
    """Self-Adaptation Mutation Rate Genetic Algorithm (SAMR-GA).

    Every member carries its own mutation standard deviation. `ask` keeps the
    best stored member unmutated (flooring its carried standard deviation at
    `params.std_best_limit`) and fills the rest of the population with members
    drawn from the better half of the stored population, perturbing their
    standard deviations by a random factor between `1 / params.std_meta` and
    `params.std_meta` and adding Gaussian noise with the resulting standard
    deviations. `tell` replaces the stored population and fitness with the
    evaluated candidates.

    Args:
        population_size: Number of candidate solutions sampled and evaluated per
            generation.
        solution: Example solution PyTree. Only its structure and leaf shapes are
            used: they set the number of search dimensions and how flat search
            vectors are unravelled into the PyTrees returned by `ask`.
        fitness_shaping_fn: Function
            `(population, fitness, state, params) -> shaped_fitness` applied to
            the raw fitness in `tell` before the algorithm update. See
            `evosax.core.fitness_shaping`.
        metrics_fn: Function `(key, population, fitness, state, params) -> metrics`
            evaluated in `tell`; its output is returned alongside the new state.

    References:
        - [Clune et al. (2008)](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1000187)
    """

    def __init__(
        self,
        population_size: int,
        solution: Solution,
        fitness_shaping_fn: Callable = identity_fitness_shaping_fn,
        metrics_fn: Callable = metrics_fn,
    ):
        super().__init__(population_size, solution, fitness_shaping_fn, metrics_fn)

        self.elite_ratio = 0.5

    @property
    def _default_params(self) -> Params:
        return Params(
            std_init=1.0,
            std_min=0.0,
            std_max=10.0,
            std_meta=2.0,
            std_best_limit=0.0001,
        )

    def _init(self, key: jax.Array, params: Params) -> State:
        state = State(
            population=jnp.full((self.population_size, self.num_dims), jnp.nan),
            fitness=jnp.full((self.population_size,), jnp.inf),
            std=jnp.full((self.population_size,), params.std_init),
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
        key_idx, key_eps_std, key_eps_x = jax.random.split(key, 3)

        # Sort population by fitness
        idx = jnp.argsort(state.fitness)
        population, std = state.population[idx], state.std[idx]

        # Select elites for mutation
        idx = jax.random.choice(key_idx, self.num_elites, (self.population_size - 1,))

        # Compute std: keep best member's std floored at std_best_limit,
        # perturb std for the remaining offspring
        eps_std = jax.random.uniform(
            key_eps_std, (self.population_size - 1,), minval=-1, maxval=1
        )
        std_best = jnp.maximum(params.std_best_limit, std[:1])
        std_offspring = std[idx] * params.std_meta**eps_std
        std = jnp.concatenate([std_best, std_offspring])
        std = jnp.clip(std, min=params.std_min, max=params.std_max)

        # Mutation: keep best member unmutated (1-elitism), mutate offspring
        eps_x = jax.random.normal(key_eps_x, (self.population_size - 1, self.num_dims))
        offspring = population[idx] + std[1:, None] * eps_x
        population = jnp.concatenate([population[:1], offspring])

        return population, state.replace(std=std)

    def _tell(
        self,
        key: jax.Array,
        population: Population,
        fitness: Fitness,
        state: State,
        params: Params,
    ) -> State:
        return state.replace(population=population, fitness=fitness)
