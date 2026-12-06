"""Direct ODE-derived supervision in physical time on the released π0.5 VT data."""

import dataclasses

from flax import nnx
from flax.nnx import bridge
import jax
import jax.numpy as jnp
from openpi.models import gemma, model, pi0, pi0_config, siglip
from openpi.shared import array_typing as at

from . import layers

DT = 0.05
H = 8


def reference_targets(key, observation, actions, train):
    """IID over the valid prefix; interpolated VT pose and categorical gripper."""
    perturb_key, times_key = jax.random.split(key)
    clean = observation.initial_pose
    valid = observation.action_valid_mask
    if clean is None or valid is None or observation.pose_scale is None:
        raise ValueError("LIBERO Virtual Target, episode mask and pose scale required")
    n = valid.astype(jnp.int32).sum(axis=-1, keepdims=True)
    q = jax.random.uniform(times_key, (clean.shape[0], H)) * n
    lo = jnp.minimum(jnp.floor(q).astype(jnp.int32), H - 1)
    nodes = jnp.concatenate([clean[:, None], actions[..., :6]], axis=1)
    left = jnp.take_along_axis(nodes, lo[..., None], axis=1)
    right = jnp.take_along_axis(nodes, (lo + 1)[..., None], axis=1)
    target = left + (right - left) * (q - lo)[..., None]
    start = clean
    if train:
        gate_key, noise_key = jax.random.split(perturb_key)
        active = jax.random.bernoulli(gate_key, 0.5, (clean.shape[0], 1))
        scale = jnp.array([0.01] * 3 + [0.03] * 3) * observation.pose_scale
        start = clean + jax.random.normal(noise_key, clean.shape) * scale * active
    target += (start - clean)[:, None] * (0.7**q)[..., None]
    grip = jnp.take_along_axis(actions[..., 6], lo, axis=1)
    return start, q * DT, target, grip, n > 0


@dataclasses.dataclass(frozen=True)
class SolutionConfig(pi0_config.Pi0Config):
    pi05: bool = True
    discrete_state_input: bool = False
    action_horizon: int = H
    head_width: int = 512
    full_expert: bool = False

    def create(self, rng):
        return (
            FullSolution(self, nnx.Rngs(rng))
            if self.full_expert
            else SmallSolution(self, nnx.Rngs(rng))
        )

    def inputs_spec(self, *, batch_size=1):
        obs, actions = super().inputs_spec(batch_size=batch_size)
        with at.disable_typechecking():
            return dataclasses.replace(
                obs,
                initial_pose=jax.ShapeDtypeStruct((batch_size, 6), jnp.float32),
                pose_scale=jax.ShapeDtypeStruct((batch_size, 6), jnp.float32),
                action_valid_mask=jax.ShapeDtypeStruct(
                    (batch_size, self.action_horizon), jnp.bool_
                ),
            ), actions


class SolutionLoss:
    def compute_loss(self, rng, observation, actions, *, train=False):
        aug, sampling = jax.random.split(rng)
        obs = model.preprocess_observation(aug, observation, train=train)
        start, t, targets, grip, valid = reference_targets(
            sampling, obs, actions, train
        )
        path, logits = self.query_actions(obs, start, t)
        pose_err = jnp.mean(((path - targets) / 0.05) ** 2, axis=-1)
        bce = jax.nn.softplus(logits) - logits * (grip > 0)
        return jnp.mean(jnp.where(valid, pose_err + 0.1 * bce, 0), axis=-1)

    def sample_actions(self, rng, observation):
        del rng
        obs = model.preprocess_observation(None, observation, train=False)
        times = jnp.broadcast_to(DT * jnp.arange(1, H + 1), (obs.state.shape[0], H))
        path, logits = self.query_actions(obs, obs.initial_pose, times)
        actions = jnp.concatenate(
            [path, jnp.where(logits >= 0, 1.0, -1.0)[..., None]], axis=-1
        )
        return jnp.pad(actions, ((0, 0), (0, 0), (0, self.action_dim - 7)))


class SmallSolution(SolutionLoss, model.BaseModel):
    embed_prefix = pi0.Pi0.embed_prefix

    def __init__(self, config, rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        vlm = gemma.get_config(config.paligemma_variant)
        llm = bridge.ToNNX(
            gemma.Module(configs=[vlm], embed_dtype=config.dtype, adarms=False)
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False])
        img = bridge.ToNNX(
            siglip.Module(
                num_classes=vlm.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(
            next(iter(config.fake_obs().images.values())), train=False, rngs=rngs
        )
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.query = nnx.Param(
            jax.random.normal(rngs.params(), (1, 1, vlm.width)) * 0.02
        )
        self.solution = layers.ConditionedMLP(
            vlm.width, 8, config.head_width, rngs=rngs
        )
        self.grip_head = layers.GripperHead(vlm.width, H, rngs=rngs)
        # Initialize the time-augmented projection last to reproduce the training RNG order.
        self.solution.inp = layers.linear(6 + 8 + 1, config.head_width, rngs=rngs)
        self.deterministic = True

    def condition(self, observation):
        prefix, valid, ar = self.embed_prefix(observation)
        query = jnp.broadcast_to(
            self.query.value, (prefix.shape[0], 1, self.query.shape[-1])
        ).astype(prefix.dtype)
        tokens = jnp.concatenate((prefix, query), axis=1)
        valid = jnp.concatenate((valid, jnp.ones((prefix.shape[0], 1), bool)), axis=1)
        ar = jnp.concatenate((ar, jnp.ones((1,), bool)))
        (out,), _ = self.PaliGemma.llm(
            [tokens],
            mask=pi0.make_attn_mask(valid, ar),
            positions=jnp.cumsum(valid, axis=1) - 1,
        )
        return out[:, -1].astype(jnp.float32)

    def query_actions(self, obs, start, t):
        return self.query_encoded(obs, start, t, self.condition(obs))

    def query_encoded(self, obs, start, t, c):
        q = t[..., None]
        a = jnp.broadcast_to(start[:, None], (*t.shape, 6))
        s = jnp.broadcast_to(obs.state[:, None, :8], (*t.shape, 8))
        network = self.solution
        h = network.inp(jnp.concatenate((a, s, q / (H * DT)), axis=-1))
        for layer, gb in zip(
            network.layers.values(), network.precompute(c), strict=True
        ):
            h = layer(h, tuple(v[:, None] for v in gb))
        # The displacement vanishes at t=0 for any network output.
        path = a + (q / DT) * 0.05 * network.out(h)
        index = jnp.clip(jnp.ceil(t / DT - 1e-6).astype(jnp.int32) - 1, 0, H - 1)
        logits = jnp.take_along_axis(self.grip_head(c), index, axis=1)
        return path, logits


class FullSolution(SolutionLoss, pi0.Pi0):
    """One expert pass. Each future time reads the same prefix and its own token."""

    def query_actions(self, obs, start, t):
        return self.query_encoded(obs, start, t, self.prefix_cache(obs))

    def prefix_cache(self, obs):
        prefix, valid, ar = self.embed_prefix(obs)
        prefix_mask = pi0.make_attn_mask(valid, ar)
        positions = jnp.cumsum(valid, axis=1) - 1
        _, cache = self.PaliGemma.llm(
            [prefix, None], mask=prefix_mask, positions=positions
        )
        return valid, cache

    def query_encoded(self, obs, start, t, encoded):
        valid, cache = encoded
        width = self.action_in_proj.out_features

        def time_features(seconds):
            z = pi0.posemb_sincos(
                seconds.reshape(-1), width, min_period=0.004, max_period=4.0
            )
            z = nnx.swish(self.time_mlp_out(nnx.swish(self.time_mlp_in(z))))
            return z.reshape((*seconds.shape, width))

        # Preserve the shape of both original action projections. Explicitly encode proprioception.
        context = jnp.concatenate((start, obs.state[..., :8]), axis=-1)
        projected = self.action_in_proj(
            jnp.pad(context, ((0, 0), (0, self.action_dim - context.shape[-1])))
        )
        tokens = projected[:, None] + time_features(t)
        batch, nq = t.shape
        suffix_mask = jnp.broadcast_to(jnp.eye(nq, dtype=bool), (batch, nq, nq))
        mask = jnp.concatenate(
            (
                jnp.broadcast_to(valid[:, None, :], (batch, nq, valid.shape[1])),
                suffix_mask,
            ),
            axis=-1,
        )
        pos = jnp.broadcast_to(jnp.sum(valid, axis=1, keepdims=True), t.shape)
        shared_ada = time_features(jnp.zeros((batch,), dtype=t.dtype))
        (_, suffix), _ = self.PaliGemma.llm(
            [None, tokens],
            mask=mask,
            positions=pos,
            kv_cache=cache,
            adarms_cond=[None, shared_ada],
        )
        output = self.action_out_proj(suffix).astype(jnp.float32)
        return start[:, None] + (t / DT)[..., None] * 0.05 * output[..., :6], output[
            ..., 6
        ]
