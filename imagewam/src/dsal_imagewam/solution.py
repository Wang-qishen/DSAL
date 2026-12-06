"""ODE-derived solution supervision on the native ImageWAM visual/action backbone."""
import torch
from torch import nn
from torch.nn import functional as F

from .head import ConditionalHead, linear32
from .model import DSALImageWAMBase


def training_queries(start, nodes, valid, std, probability, decay):
    """Physical time in 20 Hz ticks. Interpolation includes the clean initial reference."""
    batch = len(start)
    lengths = valid.sum(1)
    if torch.any(lengths < 1):
        raise ValueError("No valid future action")
    t = torch.rand(batch, 8, device=start.device) * lengths[:, None]
    knots = torch.cat((start[:, None], nodes), 1)
    left = t.long().clamp(max=nodes.shape[1]-1)
    rows = torch.arange(batch, device=start.device)[:, None]
    clean = torch.lerp(knots[rows, left], knots[rows, left+1], (t-left)[..., None])
    delta = torch.randn_like(start) * std
    delta *= torch.rand(batch, 1, device=start.device) < probability
    return start + delta, t, clean + (decay ** t)[..., None] * delta[:, None]


class ParallelSmallHead(ConditionalHead):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.inp = nn.Linear(6 + 8 + 1, self.inp.out_features)

    def query(self, feature, state, start, ticks):
        c = self.condition(feature)
        n = ticks.shape[1]
        inputs = torch.cat((start[:, None].expand(-1,n,-1), state[:, None].expand(-1,n,-1),
                            (ticks / self.horizon)[..., None]), -1)
        h = linear32(inputs, self.inp)
        for layer in self.layers:
            scale, bias = linear32(c, layer.film).chunk(2, -1)
            h = layer(h, (scale[:, None], bias[:, None]))
        pose = start[:, None] + ticks[..., None] * self.vel_scale * linear32(h, self.out)
        grip = linear32(F.silu(linear32(c, self.grip_in)), self.grip_out)
        return pose, grip


class SolutionImageWAM(DSALImageWAMBase):
    def query(self, ref, ids, text, mask, state, start, ticks, prefix=None):
        a = self.action_expert
        if self.expert_type == "small":
            feature = self._dsal_context(ref, ids, text, mask, prefix=prefix)
            return a.dsal_head.query(feature, state, start, ticks)

        # One trunk pass, shared visual KV. Each physical time attends only to
        # itself and the prefix. A separate fixed query reads the gripper logits.
        from flux2.model import timestep_embedding
        b, n = ticks.shape
        phase = ticks / self.dsal_config["horizon"]
        x = torch.cat((start[:, None].expand(-1,n,-1), phase[..., None]), -1).to(self.torch_dtype)
        query = a.pre_dit(x, torch.zeros(b, device=x.device, dtype=x.dtype))
        time = a.time_in(timestep_embedding(phase.flatten(), 256).to(x.dtype)).reshape(b,n,-1)
        h = query["tokens"] + time + a.state_embed(state.to(x.dtype))[:, None]
        query["tokens"] = torch.cat((a.grip_query.expand(b,-1,-1), h), dim=1)
        query["ids"] = a.build_action_ids(b, n+1, device=x.device, dtype=x.dtype)
        query["ids"][:, :, 1] = F.pad(ticks, (1,0)).to(x.dtype)
        hidden = self._dsal_context(ref, ids, text, mask, query=query, prefix=prefix)
        grip = a.grip_readout(hidden[:, 0]).float()
        displacement = a.post_dit(hidden[:, 1:], query)[..., :6].float()
        return start[:, None] + ticks[..., None] * self.dsal_config["vel_scale"] * displacement, grip

    def _dsal_loss(self, sample, inputs):
        start = self._normalize_reference(sample["dsal_start"].to(self.device))
        nodes = self._normalize_reference(sample["dsal_target"].to(self.device))
        valid = ~sample["action_is_pad"].to(self.device).bool()
        std = start.new_tensor([self.dsal_perturb_position_std]*3 + [self.dsal_perturb_rotation_std]*3)
        std = std / self._dsal_tensor("reference_half_range", start)
        start, t, target = training_queries(start, nodes, valid, std, self.dsal_perturb_prob, self.dsal_perturb_decay)
        text, mask = self._encode_flux2_text(sample)
        pred, grip = self.query(inputs["ref_image_latents"], inputs["ref_img_ids"], text, mask,
                                sample["proprio"][:, 0].to(self.device).float(), start, t)
        pose_loss = F.mse_loss(pred.float(), target) / self.dsal_config["vel_scale"]**2
        label = sample["dsal_grip_target"].to(self.device).float()
        grip_loss = (F.binary_cross_entropy_with_logits(grip, label, reduction="none") * valid).sum() / valid.sum()
        loss = self.loss_lambda_action * (pose_loss + self.dsal_grip_weight * grip_loss)
        return loss, {"loss_action": loss.detach().item(), "loss_solution": pose_loss.detach().item(),
                      "loss_grip": grip_loss.detach().item()}

    def _plan_pose(self, ref, ids, text, mask, state, initial, horizon, prefix=None):
        t = torch.arange(1, horizon+1, device=initial.device, dtype=torch.float32).expand(len(initial),-1)
        pose, grip = self.query(ref, ids, text, mask, state, initial, t, prefix=prefix)
        return pose, grip[:, :horizon]
