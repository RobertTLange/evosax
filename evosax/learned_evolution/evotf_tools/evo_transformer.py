from functools import partial

import jax
import jax.numpy as jnp
from flax import linen as nn

from .attention import AttentionEncoder
from .evo_modules import (
    CompressionPerceiver,
    DistributionAttention,
    DistributionUpdateNetwork,
    SolutionPerceiver,
)


class EvoTransformer(nn.Module):
    embed_dim: int
    num_heads: int
    num_latents: int
    latent_dim: int
    num_layers: int = 1
    dropout_prob: float = 0.0
    input_dropout_prob: float = 0.0
    use_bias: bool = False
    use_fitness_encoder: bool = True
    use_dist_encoder: bool = True
    use_crossd_encoder: bool = True
    out_att_maps: bool = False

    def setup(self):
        self.sol_perceiver = SolutionPerceiver(
            num_latents=self.num_latents,
            latent_dim=self.latent_dim,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            dropout_prob=self.dropout_prob,
            input_dropout_prob=self.input_dropout_prob,
            use_bias=self.use_bias,
            out_att_maps=self.out_att_maps,
        )
        self.fit_perceiver = CompressionPerceiver(
            num_latents=self.num_latents,
            latent_dim=self.latent_dim,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            dropout_prob=self.dropout_prob,
            input_dropout_prob=self.input_dropout_prob,
            use_bias=self.use_bias,
            out_att_maps=self.out_att_maps,
        )
        self.dist_encoder = DistributionAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            dropout_prob=self.dropout_prob,
            input_dropout_prob=self.input_dropout_prob,
            use_bias=self.use_bias,
            out_att_maps=self.out_att_maps,
        )
        self.crossd_encoder = CompressionPerceiver(
            num_latents=self.num_latents,
            latent_dim=self.latent_dim,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_layers=1,  # For now only with a single layer possible
            dropout_prob=self.dropout_prob,
            input_dropout_prob=self.input_dropout_prob,
            use_bias=self.use_bias,
            out_att_maps=self.out_att_maps,
        )
        self.transformer_backbone = partial(
            AttentionEncoder,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            dropout_prob=self.dropout_prob,
            input_dropout_prob=self.input_dropout_prob,
            use_bias=self.use_bias,
            out_att_maps=self.out_att_maps,
        )
        self.dist_update = partial(
            DistributionUpdateNetwork,
            embed_dim=self.embed_dim,
            dropout_prob=self.dropout_prob,
            use_bias=self.use_bias,
        )

    @nn.compact
    def __call__(
        self,
        solution_features: jax.Array,
        fitness_features: jax.Array,
        dist_features: jax.Array,
        mask=None,
        add_positional_encoding=True,
        train=False,
        verbose=False,
    ):
        batch_size, seq_len, population_size, num_dims, feature_dim = (
            solution_features.shape
        )
        sol_encoding, sol_att = self.sol_perceiver(solution_features, train)
        if self.use_fitness_encoder:
            fit_encoding, fit_att = self.fit_perceiver(fitness_features, train)
        if self.use_dist_encoder:
            dist_encoding, dist_att = self.dist_encoder(dist_features, train)
        if self.use_crossd_encoder:
            crossd_encoding, crossd_att = self.crossd_encoder(dist_features, train)

        if verbose:
            print("Solution encoding shape:", sol_encoding.shape)
            if self.use_fitness_encoder:
                print("Fitness encoding shape:", fit_encoding.shape)
            if self.use_dist_encoder:
                print("Dist encoding shape:", dist_encoding.shape)
            if self.use_crossd_encoder:
                print("Crossd encoding shape:", crossd_encoding.shape)

        sol_encoding = sol_encoding.transpose(3, 0, 1, 2, 4)
        if verbose:
            print("Solution encoding shape after reshape:", sol_encoding.shape)

        if self.use_dist_encoder:
            dist_encoding = dist_encoding.transpose(2, 0, 1, 3)
            if verbose:
                print("Dist encoding shape after reshape:", dist_encoding.shape)

        if self.use_fitness_encoder:
            sol_fit = jnp.concatenate(
                [
                    sol_encoding,
                    jnp.broadcast_to(fit_encoding[None], sol_encoding.shape),
                ],
                axis=-1,
            ).reshape(num_dims, batch_size, seq_len, -1)
        else:
            sol_fit = sol_encoding.reshape(num_dims, batch_size, seq_len, -1)

        parts = [sol_fit]
        if self.use_dist_encoder:
            parts.append(dist_encoding)
        if self.use_crossd_encoder:
            parts.append(
                jnp.broadcast_to(
                    crossd_encoding.reshape(1, batch_size, seq_len, -1),
                    (
                        num_dims,
                        batch_size,
                        seq_len,
                        crossd_encoding.shape[-2] * crossd_encoding.shape[-1],
                    ),
                )
            )

        combined_encoding = (
            parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)
        )
        if verbose:
            print("Combined encoding shape:", combined_encoding.shape)

        flat_mask = mask
        if mask is not None and mask.ndim >= 3 and mask.shape[0] == batch_size:
            flat_mask = jnp.broadcast_to(mask[None], (num_dims, *mask.shape)).reshape(
                num_dims * batch_size, *mask.shape[1:]
            )

        out, mhsa_att = self.transformer_backbone(name="DimBatchedTransformer")(
            combined_encoding.reshape(num_dims * batch_size, seq_len, -1),
            flat_mask,
            add_positional_encoding,
            train,
        )
        out = out.reshape(num_dims, batch_size, seq_len, self.embed_dim)
        if self.out_att_maps:
            mhsa_att = jnp.array(
                [
                    a.reshape(num_dims, batch_size, self.num_heads, seq_len, seq_len)
                    for a in mhsa_att
                ]
            ).transpose(2, 1, 0, 3, 4, 5)
        if verbose:
            print("Transformer output shape:", out.shape)

        distrib_out = self.dist_update(name="DistributionUpdate")(
            out.reshape(num_dims * batch_size * seq_len, self.embed_dim), train
        )
        distrib_out = distrib_out.reshape(num_dims, batch_size, seq_len, 2).transpose(
            3, 1, 2, 0
        )
        if verbose:
            print("Distribution output shape:", distrib_out.shape)

        # Collect all attention maps
        all_att_out = {"solution": sol_att, "time": mhsa_att}
        if self.use_fitness_encoder:
            all_att_out["fitness"] = fit_att
        if self.use_dist_encoder:
            all_att_out["distribution"] = dist_att
        if self.use_crossd_encoder:
            all_att_out["cross_dim"] = crossd_att
        return distrib_out, all_att_out
