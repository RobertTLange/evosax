"""Limited Memory Matrix Adaptation Evolution Strategy (Loshchilov et al., 2017).

[1] https://arxiv.org/abs/1705.06693
Note: The original paper recommends a population size of 4 + 3 * jnp.log(num_dims).
Instabilities have been observed with larger population sizes.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import struct

from evosax.core.fitness_shaping import weights_fitness_shaping_fn
from evosax.types import Fitness, Population, Solution

from .base import metrics_fn
from .ma_es import MA_ES, Params as BaseParams, State as BaseState


@struct.dataclass
class State(BaseState):
    pass


@struct.dataclass
class Params(BaseParams):
    c_d: jax.Array


class LM_MA_ES(MA_ES):
    """Limited Memory Matrix Adaptation Evolution Strategy (LM-MA-ES).

    Variant of MA-ES that replaces the full transformation matrix with
    `m = int(4 + floor(3 * log(num_dims)))` direction vectors. Samples are drawn
    from an isotropic Gaussian and transformed with these vectors; the step size
    is adapted with cumulative step length adaptation.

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

    Note:
        The original paper recommends a population size of
        `4 + 3 * jnp.log(num_dims)`. Instabilities have been observed with larger
        population sizes. The learning rates `c_c` of the direction vectors are
        capped at 2, which only has an effect if
        `population_size > 2 * num_dims`.

    References:
        - [Loshchilov et al. (2017)](https://arxiv.org/abs/1705.06693)
    """

    def __init__(
        self,
        population_size: int,
        solution: Solution,
        fitness_shaping_fn: Callable = weights_fitness_shaping_fn,
        metrics_fn: Callable = metrics_fn,
    ):
        super().__init__(population_size, solution, fitness_shaping_fn, metrics_fn)

        self.elite_ratio = 0.5
        self.use_negative_weights = False

    @property
    def _default_params(self) -> Params:
        # Calculate m for LM-MA-ES
        self.m = int(4 + jnp.floor(3 * jnp.log(self.num_dims)))

        # Get parent class parameters
        parent_params = super()._default_params

        # Override or add LM-MA-ES specific parameters
        c_d = 1 / jnp.power(1.5, jnp.arange(self.m)) / self.num_dims
        c_c = self.population_size / jnp.power(4.0, jnp.arange(self.m)) / self.num_dims
        # Above 2, sqrt(c_c * (2 - c_c)) in update_M is NaN. At 2 it is 0, so the
        # direction vector stays at its initial value of 0 and is not used.
        c_c = jnp.minimum(c_c, 2.0)

        # Set c_1 and c_mu to 0 as they're not used in LM-MA-ES
        return Params(
            std_init=parent_params.std_init,
            std_min=parent_params.std_min,
            std_max=parent_params.std_max,
            weights=parent_params.weights,
            mu_eff=parent_params.mu_eff,
            c_mean=parent_params.c_mean,
            c_std=parent_params.c_std,
            d_std=parent_params.d_std,
            c_c=c_c,
            c_1=jnp.asarray(0.0),  # Not used in LM-MA-ES
            c_mu=jnp.asarray(0.0),  # Not used in LM-MA-ES
            chi_n=parent_params.chi_n,
            c_d=c_d,
        )

    def _init(  # type: ignore[override]
        self, key: jax.Array, params: Params
    ) -> State:
        state = State(
            mean=jnp.full((self.num_dims,), jnp.nan),
            std=params.std_init,
            p_std=jnp.zeros(self.num_dims),
            M=jnp.zeros((self.m, self.num_dims)),
            z=jnp.zeros((self.population_size, self.num_dims)),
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
        z = jax.random.normal(key, (self.population_size, self.num_dims))

        d = z
        # L9-10
        for i in range(self.m):
            d = jnp.where(
                i < state.generation_counter,
                (1 - params.c_d[i]) * d
                + params.c_d[i] * jnp.dot(d, state.M[i])[:, None] * state.M[i],
                d,
            )

        population = state.mean + state.std * d
        return population, state.replace(z=z)

    def _tell(  # type: ignore[override]
        self,
        key: jax.Array,
        population: Population,
        fitness: Fitness,
        state: State,
        params: Params,
    ) -> State:
        # Update mean
        # Use the parent method to update the mean
        mean, _, _ = self.update_mean(
            population, fitness, state.mean, state.std, params
        )

        # Cumulative Step length Adaptation (CSA) - reuse from parent class
        p_std = self.update_p_std(state.p_std, jnp.dot(fitness, state.z), params)
        norm_p_std = jnp.linalg.norm(p_std)

        # Update std
        std = self.update_std(state.std, norm_p_std, params)

        # Update M matrix - specific to LM-MA-ES
        M = self.update_M(state.M, state.z, fitness, params)

        return state.replace(mean=mean, std=std, p_std=p_std, M=M)

    def update_M(  # type: ignore[override]
        self, M: jax.Array, z: jax.Array, fitness: Fitness, params: Params
    ) -> jax.Array:
        """Update the low-memory transformation matrix M.

        Args:
            M: Current direction vectors, shape `(m, num_dims)`.
            z: Standard normal samples drawn in the last `ask`, shape
                `(population_size, num_dims)`.
            fitness: Fitness-ranked recombination weights aligned with `z`,
                shape `(population_size,)`.
            params: Algorithm hyperparameters.

        Returns:
            The updated direction vectors, shape `(m, num_dims)`.
        """
        return (1 - params.c_c)[:, None] * M + jnp.sqrt(
            params.mu_eff * params.c_c * (2 - params.c_c)
        )[:, None] * jnp.dot(fitness, z)
