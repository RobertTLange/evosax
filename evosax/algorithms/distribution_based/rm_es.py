"""Rank-m Evolution Strategy (Li & Zhang, 2017).

[1] https://ieeexplore.ieee.org/document/8080257
Note: The original paper recommends a population size of 4 + 3 * jnp.log(num_dims).
Instabilities have been observed with larger population sizes.
"""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
from flax import struct

from evosax.core.fitness_shaping import weights_fitness_shaping_fn
from evosax.types import Fitness, Metrics, Population, Solution

from .base import State as BaseState, metrics_fn
from .cma_es import CMA_ES, Params as BaseParams


@struct.dataclass
class State(BaseState):
    mean: jax.Array
    std: jax.Array
    p_c: jax.Array  # p
    cumulative_rank_rate: jax.Array  # s
    P: jax.Array
    t: jax.Array
    fitness_elites_sorted: jax.Array


@struct.dataclass
class Params(BaseParams):
    T: int
    q_star: float


class Rm_ES(CMA_ES):
    """Rank-m Evolution Strategy (Rm-ES).

    Samples the population by adding a random combination of `m` stored evolution
    paths to isotropic Gaussian noise, instead of maintaining a covariance
    matrix. The step size is adapted with a rank-based success rule that compares
    the elite fitness of consecutive generations.

    Args:
        population_size: Number of candidate solutions sampled and evaluated per
            generation.
        solution: Example solution PyTree. Only its structure and leaf shapes are
            used: they set the number of search dimensions and how flat search
            vectors are unravelled into the PyTrees returned by `ask`.
        m: Number of evolution paths stored and combined into the sampling
            perturbation.
        fitness_shaping_fn: Function
            `(population, fitness, state, params) -> shaped_fitness` applied to
            the raw fitness in `tell` before the algorithm update. See
            `evosax.core.fitness_shaping`.
        metrics_fn: Function `(key, population, fitness, state, params) -> metrics`
            evaluated in `tell`; its output is returned alongside the new state.

    Note:
        The original paper recommends a population size of
        `4 + 3 * jnp.log(num_dims)`. Instabilities have been observed with larger
        population sizes.

    References:
        - [Li & Zhang (2017)](https://ieeexplore.ieee.org/document/8080257)
    """

    def __init__(
        self,
        population_size: int,
        solution: Solution,
        m: int = 1,
        fitness_shaping_fn: Callable = weights_fitness_shaping_fn,
        metrics_fn: Callable = metrics_fn,
    ):
        super().__init__(population_size, solution, fitness_shaping_fn, metrics_fn)

        self.elite_ratio = 0.5
        self.use_negative_weights = False

        # Number of evolution paths
        self.m = m

    @property
    def _default_params(self) -> Params:
        params = super()._default_params
        return Params(
            std_init=params.std_init,
            std_min=1e-3,
            std_max=params.std_max,
            weights=params.weights,
            mu_eff=params.mu_eff,
            c_mean=params.c_mean,
            c_std=jnp.asarray(0.3),
            d_std=jnp.asarray(1.0),
            c_c=2 / (self.num_dims + 7),  # Table 1
            c_1=1 / (3 * jnp.sqrt(self.num_dims) + 5),  # Table 1, c_cov renamed to c_1
            c_mu=params.c_mu,
            chi_n=params.chi_n,
            T=20,
            q_star=0.3,
        )

    def _init(  # type: ignore[override]
        self, key: jax.Array, params: Params
    ) -> State:
        state = State(
            mean=jnp.full((self.num_dims,), jnp.nan),
            std=params.std_init,
            p_c=jnp.zeros((self.num_dims,)),
            cumulative_rank_rate=jnp.asarray(0.0),
            P=jnp.zeros((self.m, self.num_dims)),
            t=jnp.zeros(self.m),
            fitness_elites_sorted=jnp.full((self.num_elites,), -jnp.inf),
            best_solution=jnp.full((self.num_dims,), jnp.nan),
            best_fitness=jnp.inf,
            generation_counter=0,
        )
        return state

    def _ask(  # type: ignore[override]
        self,
        key: jax.Array,
        state: State,
        params: Params,
    ) -> tuple[Population, State]:
        key_z, key_r = jax.random.split(key)
        z = jax.random.normal(key_z, (self.population_size, self.num_dims))
        r = jax.random.normal(key_r, (self.population_size, self.m))

        # Compute std
        a = jnp.power(jnp.sqrt(1 - params.c_1), jnp.arange(self.m + 1)[::-1])
        perturbation = a[0] * z + jnp.sqrt(params.c_1) * jnp.dot(r * a[1:], state.P)

        x = state.mean + state.std * perturbation
        return x, state

    @partial(jax.jit, static_argnames=("self",))
    def tell(  # type: ignore[override]
        self,
        key: jax.Array,
        population: Population,
        fitness: Fitness,
        state: State,
        params: Params,
    ) -> tuple[State, Metrics]:
        """Update the algorithm state with the fitness of a population.

        Args:
            key: PRNG key.
            population: Population returned by `ask`.
            fitness: Fitness of each population member, shape
                `(population_size,)`. Lower is better. NaN values mark failed
                evaluations and never become the best solution.
            state: Algorithm state returned by `ask`.
            params: Algorithm hyperparameters.

        Returns:
            A tuple `(state, metrics)` with the updated state and the output of
            `metrics_fn`.
        """
        # The success rule compares raw fitness, shaped fitness only has the weights
        state = self.update_cumulative_rank_rate(fitness, state, params)
        return super().tell(key, population, fitness, state, params)

    def _tell(  # type: ignore[override]
        self,
        key: jax.Array,
        population: Population,
        fitness: Fitness,
        state: State,
        params: Params,
    ) -> State:
        # Update mean
        mean, y_k, y_w = self.update_mean(
            population, fitness, state.mean, state.std, params
        )

        # Update std
        std = self.update_std(state.std, state.cumulative_rank_rate, params)

        # Update evolution path
        p_c = self.update_p_c(state.p_c, True, y_w, params)

        # Update P and t
        P_shifted = jnp.roll(state.P, shift=-1, axis=0)
        t_shifted = jnp.roll(state.t, shift=-1)

        # Compute condition
        if self.m > 1:
            generation_gap = state.t[1:] - state.t[:-1]
        else:
            generation_gap = jnp.zeros((self.m,))

        i_prime = jnp.argmin(generation_gap)
        T_min = generation_gap[i_prime]
        condition = (T_min > params.T) | (state.generation_counter < self.m)

        # Create masks for updating
        update_idx = jnp.arange(self.m)
        mask = update_idx >= i_prime

        # Update arrays using dynamic updates
        P = jnp.where(
            condition, P_shifted, jnp.where(mask[:, None], P_shifted, state.P)
        )
        t = jnp.where(condition, t_shifted, jnp.where(mask, t_shifted, state.t))

        # Final update
        P = P.at[-1].set(p_c)
        t = t.at[-1].set(state.generation_counter)

        return state.replace(
            mean=mean,
            std=std,
            p_c=p_c,
            P=P,
            t=t,
        )

    def update_cumulative_rank_rate(
        self, fitness: Fitness, state: State, params: Params
    ) -> State:
        """Apply the rank-based success rule (RSR).

        Args:
            fitness: Raw fitness of the population, shape `(population_size,)`.
            state: Current algorithm state.
            params: Algorithm hyperparameters.

        Returns:
            The state with the updated cumulative rank rate and elite fitness.
        """
        fitness = jnp.where(jnp.isnan(fitness), jnp.inf, fitness)
        fitness_elites_sorted = jnp.sort(fitness)[: self.num_elites]

        F = jnp.concatenate([state.fitness_elites_sorted, fitness_elites_sorted])
        ranks = jax.scipy.stats.rankdata(F, axis=-1) - 1.0
        q = (
            jnp.dot(
                params.weights[: self.num_elites],
                ranks[: self.num_elites] - ranks[self.num_elites :],
            )
            / self.num_elites
        )
        cumulative_rank_rate = (
            1 - params.c_std
        ) * state.cumulative_rank_rate + params.c_std * (q - params.q_star)

        return state.replace(
            cumulative_rank_rate=cumulative_rank_rate,
            fitness_elites_sorted=fitness_elites_sorted,
        )

    def update_std(  # type: ignore[override]
        self, std: jax.Array, cumulative_rank_rate: jax.Array, params: Params
    ) -> jax.Array:
        """Update the step size (standard deviation).

        Args:
            std: Current step size.
            cumulative_rank_rate: Cumulative rank rate of the rank-based success
                rule.
            params: Algorithm hyperparameters.

        Returns:
            The updated step size, clipped to `[params.std_min, params.std_max]`.
        """
        std = std * jnp.exp(cumulative_rank_rate / params.d_std)  # Eq. (14)
        return jnp.clip(std, min=params.std_min, max=params.std_max)
