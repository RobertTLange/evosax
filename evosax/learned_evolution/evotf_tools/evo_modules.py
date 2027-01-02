import jax
import jax.numpy as jnp
from flax import linen as nn

from .attention import AttentionEncoder
from .perceiver import PerceiverEncoder


class CompressionPerceiver(nn.Module):
    num_latents: int
    latent_dim: int
    embed_dim: int
    num_heads: int
    num_layers: int = 1
    dropout_prob: float = 0.0
    input_dropout_prob: float = 0.0
    use_bias: bool = False
    out_att_maps: bool = False

    @nn.compact
    def __call__(
        self, x: jax.Array, train: bool = False
    ) -> tuple[jax.Array, list[jax.Array]]:
        batch_size, seq_len, num_inputs, feat_dim = x.shape
        x_flat = x.reshape(batch_size * seq_len, num_inputs, feat_dim)
        encoder = PerceiverEncoder(
            num_latents=self.num_latents,
            latent_dim=self.latent_dim,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            dropout_prob=self.dropout_prob,
            input_dropout_prob=self.input_dropout_prob,
            use_bias=self.use_bias,
            out_att_maps=self.out_att_maps,
            name="CompressionPerceiver",
        )
        out, att = encoder(x_flat, None, False, train)
        out = out.reshape(batch_size, seq_len, self.num_latents, self.embed_dim)
        if self.out_att_maps:
            att = [a.reshape(batch_size, seq_len, *a.shape[1:]) for a in att]
        return out, att


class _SolutionPerceiverCore(nn.Module):
    num_latents: int
    latent_dim: int
    embed_dim: int
    num_heads: int
    num_layers: int = 1
    dropout_prob: float = 0.0
    input_dropout_prob: float = 0.0
    use_bias: bool = False
    out_att_maps: bool = False

    @nn.compact
    def __call__(
        self, x_flat: jax.Array, train: bool = False
    ) -> tuple[jax.Array, list[jax.Array]]:
        encoder = PerceiverEncoder(
            num_latents=self.num_latents,
            latent_dim=self.latent_dim,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            dropout_prob=self.dropout_prob,
            input_dropout_prob=self.input_dropout_prob,
            use_bias=self.use_bias,
            out_att_maps=self.out_att_maps,
            name="CompressionPerceiver",
        )
        return encoder(x_flat, None, False, train)


class SolutionPerceiver(nn.Module):
    num_latents: int
    latent_dim: int
    embed_dim: int
    num_heads: int
    num_layers: int = 1
    dropout_prob: float = 0.0
    input_dropout_prob: float = 0.0
    use_bias: bool = False
    out_att_maps: bool = False

    @nn.compact
    def __call__(
        self, x: jax.Array, train: bool = False
    ) -> tuple[jax.Array, list[jax.Array]]:
        batch_size, seq_len, pop_size, num_dims, feat_dim = x.shape
        x_flat = x.transpose(3, 0, 1, 2, 4).reshape(
            num_dims * batch_size * seq_len, pop_size, feat_dim
        )
        out, att = _SolutionPerceiverCore(
            num_latents=self.num_latents,
            latent_dim=self.latent_dim,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            dropout_prob=self.dropout_prob,
            input_dropout_prob=self.input_dropout_prob,
            use_bias=self.use_bias,
            out_att_maps=self.out_att_maps,
            name="SolutionPerceiver",
        )(x_flat, train)
        out = out.reshape(
            num_dims, batch_size, seq_len, self.num_latents, self.embed_dim
        )
        out = out.transpose(1, 2, 3, 0, 4)
        if self.out_att_maps:
            att = [
                a.reshape(num_dims, batch_size, seq_len, *a.shape[1:]).transpose(
                    1, 2, 0, 3, 4, 5
                )
                for a in att
            ]
        return out, att


class DistributionAttention(nn.Module):
    embed_dim: int
    num_heads: int
    num_layers: int = 1
    dropout_prob: float = 0.0
    input_dropout_prob: float = 0.0
    use_bias: bool = False
    out_att_maps: bool = False

    @nn.compact
    def __call__(
        self, x: jax.Array, train: bool = True
    ) -> tuple[jax.Array, list[jax.Array]]:
        batch_size, seq_len, num_dims, feat_dim = x.shape
        x_flat = x.reshape(batch_size * seq_len, num_dims, feat_dim)
        encoder = AttentionEncoder(
            num_heads=self.num_heads,
            embed_dim=self.embed_dim,
            num_layers=self.num_layers,
            dropout_prob=self.dropout_prob,
            input_dropout_prob=self.input_dropout_prob,
            use_bias=self.use_bias,
            out_att_maps=self.out_att_maps,
            name="DistributionAttention",
        )
        out, att = encoder(x_flat, None, False, train)
        out = out.reshape(batch_size, seq_len, num_dims, self.embed_dim)
        if self.out_att_maps:
            att = jnp.array(
                [a.reshape(batch_size, seq_len, *a.shape[1:]) for a in att]
            ).transpose(1, 2, 0, 3, 4, 5)
        return out, att


class DistributionUpdateNetwork(nn.Module):
    embed_dim: int
    dropout_prob: float = 0.0
    use_bias: bool = False

    def setup(self):
        self.output_net = [
            nn.Dense(
                features=self.embed_dim,
                kernel_init=nn.initializers.xavier_uniform(),
                bias_init=nn.initializers.zeros,
                use_bias=self.use_bias,
            ),
            nn.LayerNorm(self.use_bias),
            nn.relu,
            nn.Dropout(self.dropout_prob),
            nn.Dense(
                features=2,
                kernel_init=nn.initializers.xavier_uniform(),
                bias_init=nn.initializers.zeros,
                use_bias=self.use_bias,
            ),
        ]

    @nn.compact
    def __call__(self, x: jax.Array, train: bool = False) -> jax.Array:
        out = x
        for linear in self.output_net:
            out = (
                linear(out)
                if not isinstance(linear, nn.Dropout)
                else linear(out, deterministic=not train)
            )
        return out
