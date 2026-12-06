from flax import nnx
import dataclasses
import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class Uniform:
    bound: float

    def __call__(self, key, shape, dtype=jnp.float32):
        return jax.random.uniform(
            key, shape, dtype, minval=-self.bound, maxval=self.bound
        )


def linear(in_features, out_features, *, rngs, zero=False):
    """Use the PyTorch Linear initialization, or an all-zero output projection."""
    # NNX stores the initializer as static graph metadata. A closure created on
    # every init would make eval_shape and actual init graph definitions unequal.
    init = jax.nn.initializers.zeros if zero else Uniform(in_features**-0.5)
    return nnx.Linear(
        in_features, out_features, kernel_init=init, bias_init=init, rngs=rngs
    )


class GripperHead(nnx.Module):
    """A two-layer gripper classifier with one output per control step."""

    def __init__(self, cond_dim, horizon, *, rngs):
        self.hidden = linear(cond_dim, cond_dim, rngs=rngs)
        self.output = linear(cond_dim, horizon, rngs=rngs)

    def __call__(self, c):
        return self.output(jax.nn.silu(self.hidden(c)))


class FiLMLayer(nnx.Module):
    def __init__(self, width, cond_dim, *, rngs):
        self.lin = linear(width, width, rngs=rngs)
        self.film = linear(cond_dim, 2 * width, rngs=rngs)

    def __call__(self, h, gb):
        gain, bias = gb
        return h + jax.nn.silu(self.lin(h) * (1 + gain) + bias)


class ConditionedMLP(nnx.Module):
    def __init__(self, cond_dim, state_dim, width, *, rngs, num_layers=4):
        self.inp = linear(6 + state_dim, width, rngs=rngs)
        # String-keyed modules keep compatibility with OpenPI's slash-key loader.
        self.layers = nnx.Dict(
            {
                f"layer_{i}": FiLMLayer(width, cond_dim, rngs=rngs)
                for i in range(num_layers)
            }
        )
        self.out = linear(width, 6, zero=True, rngs=rngs)

    def precompute(self, c):
        return [jnp.split(layer.film(c), 2, axis=-1) for layer in self.layers.values()]
