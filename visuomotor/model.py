"""A conditional, single-pass DSAL action head and its analytical targets."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .pose import pose_signal_torch


# Approximate numbers of learned parameters outside the image encoder.
CAPACITIES = {"1.5M": (191, 136), "6M": (286, 512), "12M": (948, 512),
              "24M": (1732, 512), "48M": (2823, 512)}
HISTORY = 8
CHUNK = 8
DT = .05


class FiLMLayer(nn.Module):
    def __init__(self, width, cond_dim):
        super().__init__()
        self.lin = nn.Linear(width, width)
        self.film = nn.Linear(cond_dim, 2 * width)

    def forward(self, h, condition):
        gain, bias = self.film(condition).chunk(2, dim=-1)
        return h + F.silu(self.lin(h) * (1 + gain[:, None]) + bias[:, None])


class ActionHead(nn.Module):
    def __init__(self, width, cond_dim):
        super().__init__()
        self.inp = nn.Linear(9, width)
        self.layers = nn.ModuleList(FiLMLayer(width, cond_dim) for _ in range(4))
        self.out = nn.Linear(width, 7)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("motion_scale", torch.tensor([.05] * 6 + [1.]))

    def forward(self, initial, condition, times):
        initial = initial[:, None].expand(-1, times.shape[1], -1)
        phase = torch.stack((torch.zeros_like(times), times), dim=-1) / .4
        h = self.inp(torch.cat((initial, phase), dim=-1))
        for layer in self.layers:
            h = layer(h, condition)
        return initial + (times / DT)[..., None] * (self.out(h) * self.motion_scale)


class DSALPolicy(nn.Module):
    def __init__(self, capacity="24M"):
        super().__init__()
        width, cond_dim = CAPACITIES[capacity]
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        for name, old in list(self.encoder.named_modules()):
            if isinstance(old, nn.BatchNorm2d):
                parent, _, key = name.rpartition(".")
                setattr(self.encoder.get_submodule(parent), key,
                        nn.GroupNorm(old.num_features // 16, old.num_features))
        self.cond_net = nn.Sequential(nn.Linear((512 + 8 + 512) * HISTORY, cond_dim),
                                      nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.head = ActionHead(width, cond_dim)
        for name, size in (("action", 7), ("state", 8)):
            self.register_buffer(name + "_scale", torch.ones(size))
            self.register_buffer(name + "_offset", torch.zeros(size))
        self.register_buffer("image_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def condition(self, images, states, embeddings):
        batch = images.shape[0]
        rgb = images[:, :HISTORY].reshape(-1, *images.shape[2:]).float() / 255.
        rgb = (rgb * 2. - 1. - self.image_mean) / self.image_std
        visual = self.encoder(rgb).reshape(batch, HISTORY, 512)
        state = states[:, :HISTORY] * self.state_scale + self.state_offset
        features = torch.cat((visual, state, embeddings[:, :HISTORY]), dim=-1)
        return self.cond_net(features.flatten(1))

    def loss(self, images, states, embeddings, actions, valid, query_rng, noise_rng):
        condition = self.condition(images, states, embeddings)
        actions = actions * self.action_scale + self.action_offset
        # At row j, the pose target came from command j-1, the gripper from j.
        nodes = torch.cat((actions[:, 7:16, :6], actions[:, 6:15, 6:]), dim=-1)
        node_valid = valid[:, 7:16] & valid[:, 6:15]
        initial = nodes[:, 0]
        delta = torch.zeros_like(initial)
        if self.training:
            active = torch.rand((len(initial), 1), device=initial.device, generator=noise_rng) < .5
            noise = torch.randn(initial[:, :6].shape, device=initial.device, generator=noise_rng)
            std = initial.new_tensor([.01] * 3 + [.03] * 3) * self.action_scale[:6]
            delta[:, :6] = noise * std * active

        intervals = (node_valid.long().cumprod(-1).sum(-1) - 1).clamp_min(0)
        bins = torch.arange(CHUNK, device=initial.device)[None]
        weights = (bins < intervals.clamp_min(1)[:, None]).float()
        index = torch.multinomial(weights, CHUNK, replacement=True, generator=query_rng)
        frac = torch.rand(index.shape, device=initial.device, generator=query_rng) * .9998 + .0001
        times = (index.float() + frac) * DT
        row = index[..., None].expand(-1, -1, 7)
        lo = nodes.gather(1, row)
        reference = lo + frac[..., None] * (nodes.gather(1, row + 1) - lo)
        decay_rate = -math.log(.7) / DT
        target = reference + torch.exp(-decay_rate * times[..., None]) * delta[:, None]
        error = self.head(initial + delta, condition, times) - target
        cost = (error[..., :6] / .05).square().mean(-1) + error[..., 6].square()
        mask = (intervals > 0)[:, None].expand_as(cost)
        return (cost * mask).sum() / mask.sum().clamp_min(1)

    @torch.inference_mode()
    def predict(self, images, states, embeddings, previous=None):
        """Return physical virtual targets. Carry the last continuous target across chunks."""
        condition = self.condition(images, states, embeddings)
        if previous is None:
            pose = pose_signal_torch(states[:, -1])
            previous = torch.cat((pose, -torch.ones_like(pose[:, :1])), -1)
        initial = previous * self.action_scale + self.action_offset
        times = torch.arange(1, CHUNK + 1, device=initial.device) * DT
        predicted = self.head(initial, condition, times[None].expand(len(initial), -1))
        return (predicted - self.action_offset) / self.action_scale
