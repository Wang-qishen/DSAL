"""DSAL π₀.₅ training and normalization for LIBERO."""

import dataclasses
from pathlib import Path

from flax.traverse_util import flatten_dict, unflatten_dict
import numpy as np
from openpi import transforms
from openpi.models import model
from openpi.policies import libero_policy
from openpi.shared import download
from openpi.training import config, optimizer, weight_loaders

from .model import SolutionConfig

VARIANTS = ("small", "full-pretrained", "full-random")
REPO_ID = "physical-intelligence/libero"
BASE_PARAMS = "gs://openpi-assets/checkpoints/pi05_base/params"

# The second Gemma stream is the action expert in the released π₀.₅ checkpoint.
EXPERT_MODULES = {
    "attn_vec_einsum_1",
    "q_einsum_1",
    "kv_einsum_1",
    "mlp_1",
    "pre_attention_norm_1",
    "pre_ffw_norm_1",
    "final_norm_1",
}


def expert_key(key):
    return key.startswith("PaliGemma/llm/") and bool(
        set(key.split("/")) & EXPERT_MODULES
    )


@dataclasses.dataclass(frozen=True)
class BackboneWeights:
    source: str
    variant: str

    def load(self, reference):
        src = flatten_dict(
            model.restore_params(
                download.maybe_download(self.source), restore_type=np.ndarray
            ),
            sep="/",
        )
        dst = flatten_dict(reference, sep="/")
        if not any(expert_key(k) for k in src):
            raise ValueError("Expected a full upstream π₀.₅ checkpoint")

        def backbone_keys(tree):
            return {k for k in tree if k.startswith("PaliGemma/") and not expert_key(k)}

        keep = backbone_keys(src)
        if keep != backbone_keys(dst):
            raise ValueError("Incomplete pretrained VLM parameter tree")
        if self.variant == "full-random" and src.keys() != dst.keys():
            raise ValueError(
                "The full action expert must retain the native parameter layout"
            )
        if self.variant == "small":
            roots = {k.split("/")[0] for k in dst if k not in keep}
            if roots != {"solution", "query", "grip_head"} or any(
                expert_key(k) for k in dst
            ):
                raise ValueError(f"Unexpected small action head parameters: {roots}")
        for k in keep:
            if src[k].shape != dst[k].shape:
                raise ValueError(f"Pretrained weight shape mismatch: {k}")
            dst[k] = src[k].astype(dst[k].dtype)
        return unflatten_dict(dst, sep="/")


@dataclasses.dataclass(frozen=True)
class CacheConfig(config.DataConfig):
    target_cache: str | None = None


@dataclasses.dataclass(frozen=True)
class VirtualTargetInputs(libero_policy.LiberoInputs):
    def __call__(self, data):
        result = super().__call__(data)
        result["state"] = np.asarray(data["proprioception"], dtype=np.float32)
        result["initial_pose"] = np.asarray(data["initial_pose"], dtype=np.float32)
        if result["state"].shape != (8,) or result["initial_pose"].shape != (6,):
            raise ValueError("Expected 8D proprioception and a 6D starting action")
        if "actions_is_pad" in data:
            result["action_valid_mask"] = ~np.asarray(
                data["actions_is_pad"], dtype=bool
            )
        return result


@dataclasses.dataclass(frozen=True)
class LiberoData(config.LeRobotLiberoDataConfig):
    def create(self, assets_dirs, model_config):
        base = super().create(assets_dirs, model_config)
        columns = dict(base.repack_transforms.inputs[0].structure)
        columns.update(
            actions_is_pad="actions_is_pad",
            initial_pose="initial_pose",
            proprioception="proprioception",
        )
        return dataclasses.replace(
            base,
            use_quantile_norm=False,
            repack_transforms=transforms.Group(
                inputs=[transforms.RepackTransform(columns)]
            ),
            data_transforms=transforms.Group(
                inputs=[VirtualTargetInputs(model_config.model_type)],
                outputs=[libero_policy.LiberoOutputs()],
            ),
        )


def configuration(variant, assets, *, output=None, base_params=BASE_PARAMS):
    if variant not in VARIANTS:
        raise ValueError(f"Choose a π₀.₅ action head from {VARIANTS}")
    assets = Path(assets).resolve()
    data = LiberoData(
        repo_id=REPO_ID,
        assets=config.AssetsConfig(assets_dir=str(assets)),
        base_config=CacheConfig(
            target_cache=str(assets / "targets.npz"), prompt_from_task=True
        ),
    )
    loader = (
        weight_loaders.CheckpointWeightLoader(base_params)
        if variant == "full-pretrained"
        else BackboneWeights(base_params, variant)
    )
    return config.TrainConfig(
        name=f"dsal-pi05-{variant}",
        exp_name="libero",
        model=SolutionConfig(full_expert=variant != "small"),
        data=data,
        weight_loader=loader,
        fsdp_devices=8,
        batch_size=384,
        num_workers=8,
        seed=42,
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=100, peak_lr=5e-5, decay_steps=7120, decay_lr=5e-6
        ),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=None,
        num_train_steps=2136,
        save_interval=356,
        keep_period=356,
        log_interval=50,
        checkpoint_base_dir=str(output or "checkpoints"),
        wandb_enabled=False,
    )
