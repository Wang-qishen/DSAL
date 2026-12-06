"""Shared training, inference and visual-prefix attention for DSAL action experts."""
from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .backbones.base import ImageWAM
from .head import ConditionalHead, reference_to_command, state_to_reference
from .checkpoint import make_binding, save_weights, strict_load_checkpoint

logger = logging.getLogger(__name__)


class DSALImageWAMBase(ImageWAM):
    def save_checkpoint(self, path, optimizer=None, step=None):
        save_weights(self, path, step, optimizer)

    def load_checkpoint(self, path, optimizer=None):
        return strict_load_checkpoint(self, path, optimizer=optimizer)

    def _dsal_tensor(self, key, like):
        # Keep geometry constants at FP32 precision through DeepSpeed bf16 casts.
        return torch.tensor(self.dsal_metadata[key], device=like.device, dtype=torch.float32)

    def _normalize_reference(self, r):
        return (r.float() - self._dsal_tensor("reference_center", r)) / self._dsal_tensor("reference_half_range", r)

    def _denormalize_reference(self, r):
        return r.float() * self._dsal_tensor("reference_half_range", r) + self._dsal_tensor("reference_center", r)

    def _dsal_query_pre(self, batch_size):
        a = self.action_expert
        tokens = a.dsal_query.expand(batch_size, -1, -1)
        vec = a.dsal_context_vec.expand(batch_size, -1)
        double = a.double_stream_modulation_img(vec)
        single, _ = a.single_stream_modulation(vec)
        ids = a.build_action_ids(batch_size, 1, device=tokens.device, dtype=tokens.dtype)
        return {"tokens": tokens, "ids": ids,
                "t_mod": {"vec": vec, "double_img": double, "single": single}}

    def _dsal_prefix(self, ref_tokens, ref_ids, text, text_mask):
        b = ref_tokens.shape[0]
        empty = ref_tokens[:, :0]
        pre = self.video_expert.pre_dit(
            x=empty, timestep=ref_tokens.new_zeros(b), context=text,
            context_mask=text_mask, ref_image_hidden_states=ref_tokens,
            target_img_ids=ref_ids[:, :0], ref_img_ids=ref_ids)
        prefix_mask = self._build_mot_attention_mask_flux2(
            batch_size=b, txt_len=int(pre["txt_len"]), target_len=0,
            cond_len=int(pre["cond_len"]), action_len=0, device=ref_tokens.device,
            text_attention_mask=pre["text_mask"])

        def prefill():
            return self.mot.prefill_flux2_video_cache(
                video_tokens=pre["tokens"], video_freqs=pre["freqs"],
                video_t_mod=pre["t_mod"], attention_mask=prefix_mask)

        # Retain gradients through the visual prefix during joint training.
        cache = checkpoint(prefill, use_reentrant=False) if torch.is_grad_enabled() else prefill()
        return pre, cache

    def _read_dsal_prefix(self, ref_tokens, pre, cache, query=None):
        b = ref_tokens.shape[0]
        single_reader = query is None
        query = self._dsal_query_pre(b) if single_reader else query
        length = query["tokens"].shape[1]
        mask = self._build_mot_attention_mask_flux2(
            batch_size=b, txt_len=int(pre["txt_len"]), target_len=0,
            cond_len=int(pre["cond_len"]), action_len=length, device=ref_tokens.device,
            text_attention_mask=pre["text_mask"])
        if not single_reader:
            for attention in mask.values():
                attention[:, -length:, -length:] = torch.eye(length, device=attention.device, dtype=torch.bool)
        tokens = self.mot.forward_action_with_video_cache(
            action_tokens=query["tokens"], action_freqs=None,
            action_t_mod=query["t_mod"], action_context_payload={"ids": query["ids"]},
            video_kv_cache=cache, attention_mask=mask,
            video_seq_len=int(pre["txt_len"]) + int(pre["cond_len"]))
        return tokens[:, 0] if single_reader else tokens

    def _dsal_context(self, ref_tokens, ref_ids, text, text_mask, query=None, prefix=None):
        pre, cache = self._dsal_prefix(ref_tokens, ref_ids, text, text_mask) if prefix is None else prefix
        return self._read_dsal_prefix(ref_tokens, pre, cache, query)



    def iter_training_losses(self, sample, tiled=False):
        inputs = self.build_inputs_flux2(sample, tiled=tiled)
        # Preserve vanilla future-image FM, replacing only the action objective.
        yield super()._training_loss_flux2(sample, tiled=tiled, inputs=inputs)
        yield self._dsal_loss(sample, inputs)

    def training_objective_count(self):
        return 2

    def training_loss(self, sample, tiled=False):
        terms = list(self.iter_training_losses(sample, tiled=tiled))
        metrics = {}
        for _, values in terms:
            for k, v in values.items():
                metrics[k] = metrics.get(k, 0) + v
        return sum(x[0] for x in terms), metrics

    @torch.no_grad()
    def infer_action(self, prompt, input_image, action_horizon, proprio=None,
                     context=None, context_mask=None, raw_proprio=None,
                     dsal_reference=None, **kwargs):
        if raw_proprio is None:
            raise ValueError("DSAL inference requires raw_proprio for the closed-loop reference tracker")
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image[None]
        ref, ids = self._encode_flux2_image_tokens(input_image.to(self.device, dtype=self.torch_dtype), time_value=10.0)
        text, text_mask = self._prepare_flux2_infer_text(None if context is not None else prompt, context, context_mask)
        raw = torch.as_tensor(raw_proprio, device=self.device, dtype=torch.float32).reshape(-1, 8)
        s = torch.as_tensor(proprio, device=self.device, dtype=torch.float32).reshape(-1, 8)
        initial = state_to_reference(raw, self.dsal_metadata["geometry"]) if dsal_reference is None else torch.as_tensor(dsal_reference, device=self.device, dtype=torch.float32).reshape(-1, 6)
        traj, grip_logits = self._plan_pose(ref, ids, text, text_mask, s, self._normalize_reference(initial), action_horizon)
        targets = self._denormalize_reference(traj)
        grip = (grip_logits >= 0).float()
        # This normalized preview supports existing logging. The evaluator must
        # recompute each command against the live observation at execution time.
        cmd = reference_to_command(targets, raw[:, None].expand(-1, action_horizon, -1), self.dsal_metadata["geometry"])
        raw_action = torch.cat((cmd, grip[..., None]), -1)
        amin = self._dsal_tensor("action_min", raw_action)
        amax = self._dsal_tensor("action_max", raw_action)
        normalized = 2 * (raw_action - amin) / (amax - amin) - 1
        return {"action": normalized, "dsal_targets": targets, "dsal_gripper": grip,
                "dsal_initial": initial, "num_queries": action_horizon}



def create_small_reader(dsal, **kwargs):
    from omegaconf import OmegaConf
    from .runtime import create_imagewam_flux2_klein
    cfg = OmegaConf.to_container(dsal, resolve=True) if OmegaConf.is_config(dsal) else dict(dsal)
    for key in ("perturb_prob", "perturb_decay"):
        if not 0 <= float(cfg.get(key, 0.5 if key == "perturb_prob" else 0.7)) <= 1:
            raise ValueError(f"{key} must be between zero and one")
    for key in ("perturb_position_std", "perturb_rotation_std", "grip_weight"):
        if float(cfg.get(key, 0.01 if key == "perturb_position_std" else 0.03 if key == "perturb_rotation_std" else 0.1)) < 0:
            raise ValueError(f"{key} must be nonnegative")
    from .sidecar import load_metadata
    metadata_path = cfg.get("metadata_path") or str(Path(cfg["sidecar_dir"]) / "metadata.json")
    metadata = load_metadata(metadata_path)
    binding = make_binding(metadata, {**kwargs, "dsal": cfg})
    model = create_imagewam_flux2_klein(**kwargs)
    if model.stack != "flux2" or model._flux2_action_uses_noise_context():
        raise ValueError("Expected ImageWAM with FLUX.2 prefix-only attention")
    model.__class__ = DSALImageWAMBase
    model.dsal_metadata = metadata
    model.dsal_binding = binding
    model.dsal_config = cfg
    model.dsal_perturb_prob = float(cfg.get("perturb_prob", 0.5))
    model.dsal_perturb_position_std = float(cfg.get("perturb_position_std", 0.01))
    model.dsal_perturb_rotation_std = float(cfg.get("perturb_rotation_std", 0.03))
    model.dsal_perturb_decay = float(cfg.get("perturb_decay", 0.7))
    model.dsal_grip_weight = float(cfg.get("grip_weight", 0.1))
    a = model.action_expert
    from flux2.model import timestep_embedding
    with torch.no_grad():
        vec = a.time_in(timestep_embedding(torch.zeros(1, device=model.device), 256).to(model.torch_dtype)).detach()
    a.dsal_query = nn.Parameter(torch.randn(1, 1, a.hidden_dim, device=model.device, dtype=model.torch_dtype) * 0.02)
    a.dsal_context_vec = nn.Parameter(vec)
    # Retain all expert attention blocks and modulation weights, discard the unused
    # noisy-action input, flow-time embedder, and action velocity output head.
    a.action_encoder = nn.Identity()
    a.time_in = nn.Identity()
    a.head = nn.Identity()
    # Initialize the context reader before the time-conditioned readout. Preserving
    # this order reproduces the seeded initialization of the small-expert recipe.
    a.dsal_head = ConditionalHead(feature_dim=a.hidden_dim, cond_dim=cfg["cond_dim"],
                                 width=cfg["width"], layers=cfg["layers"],
                                 horizon=cfg["horizon"], vel_scale=cfg["vel_scale"]).to(model.device)
    return model
