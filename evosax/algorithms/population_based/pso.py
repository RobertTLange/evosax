"""Particle Swarm Optimization (Kennedy & Eberhart, 1995).

[1] https://ieeexplore.ieee.org/document/488968
"""

from collections.abc import Callable
from functools import partial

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
    population_best: Population
    fitness_best: Fitness
    velocity: jax.Array


@struct.dataclass
class Params(BaseParams):
    inertia_coeff: float  # w momentum of velocity
    cognitive_coeff: float  # c_1 cognitive "force" multiplier
    social_coeff: float  # c_2 social "force" multiplier


class PSO(PopulationBasedAlgorithm):
    """Particle Swarm Optimization (PSO).

    The stored population holds the particle positions; the state also keeps a
    velocity and a personal best per particle. `ask` updates each velocity from
    its inertia and the attraction to the particle's personal best and to the
    best personal best of the swarm, and returns the positions moved by the new
    velocities. `tell` stores the evaluated positions and updates the personal
    bests.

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
        - [Kennedy & Eberhart (1995)](https://ieeexplore.ieee.org/document/488968)
    """

    def __init__(
        self,
        population_size: int,
        solution: Solution,
        fitness_shaping_fn: Callable = identity_fitness_shaping_fn,
        metrics_fn: Callable = metrics_fn,
    ):
        super().__init__(population_size, solution, fitness_shaping_fn, metrics_fn)

    @property
    def _default_params(self) -> Params:
        # Clerc-Kennedy constriction defaults (order-1 and Poli 2009 order-2 stable)
        return Params(
            inertia_coeff=0.729844,
            cognitive_coeff=1.49618,
            social_coeff=1.49618,
        )

    def _init(self, key: jax.Array, params: Params) -> State:
        state = State(
            population=jnp.full((self.population_size, self.num_dims), jnp.nan),
            fitness=jnp.full((self.population_size,), jnp.inf),
            population_best=jnp.full((self.population_size, self.num_dims), jnp.nan),
            fitness_best=jnp.full((self.population_size,), jnp.inf),
            velocity=jnp.zeros((self.population_size, self.num_dims)),
            best_solution=jnp.full((self.num_dims,), jnp.nan),
            best_fitness=jnp.inf,
            generation_counter=0,
        )
        return state

    @partial(jax.jit, static_argnames=("self",))
    def init(
        self,
        key: jax.Array,
        population: Population,
        fitness: Fitness,
        params: Params,
    ) -> State:
        """Initialize PSO, seeding personal bests from the initial population.

        Args:
            key: PRNG key.
            population: Initial particle positions, a PyTree with the structure of
                `solution` and a leading population axis on every leaf.
            fitness: Raw fitness of the initial population. Lower is better. NaN
                values mark failed evaluations and never become the best
                solution.
            params: Algorithm hyperparameters, e.g. `default_params`.

        Returns:
            The initial algorithm state. The personal best of every particle is
            its initial position and all velocities are zero.
        """
        state = super().init(key, population, fitness, params)
        return state.replace(
            population_best=state.population,
            fitness_best=self._postprocess_fitness(fitness, state.fitness),
        )

    def _postprocess_fitness(self, raw_fitness: Fitness, fitness: Fitness) -> Fitness:
        """Keep failed evaluations out of personal-best comparisons."""
        return jnp.where(jnp.isnan(raw_fitness), jnp.inf, fitness)

    def _ask(
        self,
        key: jax.Array,
        state: State,
        params: Params,
    ) -> tuple[Population, State]:
        # Get global best from personal bests (seeded at init)
        best_global_idx = jnp.argmin(state.fitness_best)
        best_global = state.population_best[best_global_idx]

        def _ask_velocity(key, velocity, member, member_best):
            # Sharing r1, r2 across dimensions seems more robust
            r1, r2 = jax.random.uniform(key, (2,))
            return (
                params.inertia_coeff * velocity
                + params.cognitive_coeff * r1 * (member_best - member)
                + params.social_coeff * r2 * (best_global - member)
            )

        # Update particle positions with velocity
        keys = jax.random.split(key, self.population_size)
        velocity = jax.vmap(_ask_velocity)(
            keys, state.velocity, state.population, state.population_best
        )
        x = state.population + velocity
        return x, state.replace(velocity=velocity)

    def _tell(
        self,
        key: jax.Array,
        population: Population,
        fitness: Fitness,
        state: State,
        params: Params,
    ) -> State:
        replace = fitness <= state.fitness_best
        population_best = jnp.where(
            replace[..., None], population, state.population_best
        )
        fitness_best = jnp.where(replace, fitness, state.fitness_best)
        return state.replace(
            population=population,
            fitness=fitness,
            population_best=population_best,
            fitness_best=fitness_best,
        )
