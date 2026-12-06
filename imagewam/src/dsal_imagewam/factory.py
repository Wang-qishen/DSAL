"""Create the small and full-capacity DSAL action experts for ImageWAM."""
from pathlib import Path
import logging
import torch
from torch import nn
from omegaconf import OmegaConf

from .checkpoint import make_binding
from .model import create_small_reader
from .runtime import create_imagewam_flux2_klein
from .sidecar import load_metadata
from .solution import ParallelSmallHead, SolutionImageWAM


def load_interndata_expert(model, path):
    # The released 16D checkpoint and the 7D LIBERO model share every transformer block.
    source = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    state = source["mot"]
    target = model.mot.state_dict()
    projections = ("mixtures.action.action_encoder.", "mixtures.action.head.linear.")
    inherited, fresh = {}, []
    for key, value in target.items():
        if key.startswith(projections):
            fresh.append(key)
            continue
        if key not in state or value.shape != state[key].shape:
            raise ValueError(f"Unmatched pretrained parameter {key}")
        inherited[key] = state[key]
    unexpected = set(state).difference(target)
    if unexpected or set(model.mot.load_state_dict(inherited, strict=False).missing_keys) != set(fresh):
        raise ValueError(f"Unexpected InternData checkpoint schema: {sorted(unexpected)[:4]}")
    blocks = {tuple(k.split(".")[2:4]) for k in inherited if k.startswith(("mixtures.action.double_blocks.", "mixtures.action.single_blocks."))}
    if len(blocks) != 25:
        raise ValueError(f"Expected 25 pretrained action blocks, got {len(blocks)}")
    # Reset the 16D proprio projection for the new 8D observation.
    if source["proprio_encoder"]["weight"].shape[1] != 16 or model.proprio_encoder.in_features != 8:
        raise ValueError("Unexpected observation projection")
    # The visual wrapper exposes aliases for its FLUX blocks. Count each physical
    # parameter once, as in the optimizer, independent of checkpoint key aliases.
    loaded_numel = sum(param.numel() for name, param in model.mot.named_parameters() if name in inherited)
    model.transfer_audit = dict(action_blocks=len(blocks), inherited_unique_parameter_elements=loaded_numel,
                                fresh=fresh + ["proprio_encoder.weight", "proprio_encoder.bias"])
    logging.getLogger(__name__).info("InternData-A1 transfer %s", model.transfer_audit)


def create_model(dsal, **kwargs):
    config = OmegaConf.to_container(dsal, resolve=True) if OmegaConf.is_config(dsal) else dict(dsal)
    variant = config["expert_type"]
    if variant not in ("small", "full", "full-a1"):
        raise ValueError(variant)
    if variant == "small":
        model = create_small_reader(config, **kwargs)
        model.__class__ = SolutionImageWAM
        model.action_expert.dsal_head = ParallelSmallHead(feature_dim=model.action_expert.hidden_dim,
            cond_dim=config["cond_dim"], layers=config["layers"], width=config["width"],
            horizon=config["horizon"], vel_scale=config["vel_scale"]).to(model.device)
    else:
        model = create_imagewam_flux2_klein(**kwargs)
        if variant == "full-a1" and kwargs.get("action_dit_pretrained_path"):
            load_interndata_expert(model, config["interndata_weights"])
        model.dsal_metadata = load_metadata(Path(config["sidecar_dir"]) / "metadata.json")
        model.dsal_binding = make_binding(model.dsal_metadata, dict(dsal=config, **kwargs))
        model.dsal_config = config
        model.__class__ = SolutionImageWAM
        for key in ("perturb_prob","perturb_decay","perturb_position_std","perturb_rotation_std","grip_weight"):
            setattr(model, "dsal_"+key, float(config[key]))
        act = model.action_expert
        act.state_embed = nn.Linear(8, act.hidden_dim).to(device=model.device, dtype=model.torch_dtype)
        act.grip_query = nn.Parameter(torch.zeros(1,1,act.hidden_dim, device=model.device, dtype=model.torch_dtype))
        act.grip_readout = nn.Linear(act.hidden_dim, config["horizon"]).to(device=model.device,dtype=model.torch_dtype)
    model.expert_type = variant
    return model
