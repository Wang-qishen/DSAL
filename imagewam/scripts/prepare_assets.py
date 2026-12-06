"""Prepare the public FastWAM v2 archives and the Klein VAE in native key format."""
import argparse
import json
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory


def unpack(root):
    archives = root / "archives"
    for suite in ("spatial", "object", "goal", "10"):
        name = f"libero_{suite}_no_noops_lerobot"
        if (root / name / "meta/info.json").is_file():
            continue
        with TemporaryDirectory(dir=root) as temp, tarfile.open(archives / (name + ".tar.gz")) as archive:
            for member in archive:
                if member.isfile() or member.isdir():
                    archive.extract(member, temp, filter="data")
                else:
                    raise ValueError(f"Unexpected archive entry {member.name}")
            infos = list(Path(temp).glob("**/meta/info.json"))
            if len(infos) != 1:
                raise ValueError(f"Expected one dataset in {name}")
            source = infos[0].parent.parent
            source.rename(root / name)
        print(name, flush=True)
    infos = [json.loads(p.read_text()) for p in root.glob("libero_*_no_noops_lerobot/meta/info.json")]
    counts = tuple(sum(x[k] for x in infos) for k in ("total_episodes", "total_frames"))
    if counts != (1712, 277713):
        raise ValueError(f"Unexpected data population {counts}")


def native_key(k):
    if k.startswith("quant_conv."):
        return "encoder." + k
    if k.startswith("post_quant_conv."):
        return "decoder." + k
    k = re.sub(r"encoder\.down_blocks\.(\d+)", r"encoder.down.\1", k)
    k = re.sub(r"decoder\.up_blocks\.(\d+)", lambda m: f"decoder.up.{3-int(m[1])}", k)
    k = re.sub(r"mid_block\.resnets\.(\d+)", lambda m: f"mid.block_{int(m[1])+1}", k)
    k = k.replace("mid_block.attentions.0.", "mid.attn_1.")
    for src, dst in ((".resnets.", ".block."), (".group_norm.", ".norm."), (".to_q.", ".q."),
                     (".to_k.", ".k."), (".to_v.", ".v."), (".to_out.0.", ".proj_out."),
                     (".downsamplers.0.", ".downsample."), (".upsamplers.0.", ".upsample."),
                     (".conv_shortcut.", ".nin_shortcut."), (".conv_norm_out.", ".norm_out.")):
        k = k.replace(src, dst)
    return k


def convert_vae(directory):
    import torch
    from safetensors.torch import load_file, save_file
    from flux2.autoencoder import AutoEncoder, AutoEncoderParams

    with torch.device("meta"):
        model = AutoEncoder(AutoEncoderParams())
    expected = model.state_dict()
    state = {}
    for key, value in load_file(str(directory / "vae/diffusion_pytorch_model.safetensors")).items():
        target = native_key(key)
        if value.ndim == 2 and expected[target].ndim == 4:
            value = value[:, :, None, None]
        if target in state or expected[target].shape != value.shape:
            raise ValueError(f"Invalid conversion at {key}")
        state[target] = value
    model.load_state_dict(state, assign=True, strict=True)
    model.eval()
    # Verify the translated native encoder numerically against the released Diffusers encoder.
    from diffusers import AutoencoderKLFlux2
    reference = AutoencoderKLFlux2.from_pretrained(str(directory / "vae"), local_files_only=True).float().eval()
    x = torch.linspace(-1, 1, 3*64*64).reshape(1,3,64,64)
    with torch.inference_mode():
        z = reference.encode(x).latent_dist.mode()
        z = torch.nn.functional.pixel_unshuffle(z, 2)
        z = (z - reference.bn.running_mean[None,:,None,None]) / (reference.bn.running_var[None,:,None,None] + reference.bn.eps).sqrt()
        torch.testing.assert_close(model.float().encode(x), z, atol=2e-4, rtol=2e-4)
    path = directory / "ae-klein-native.safetensors"
    if not path.exists():
        with TemporaryDirectory(dir=directory) as temp:
            out = Path(temp) / path.name
            save_file(state, str(out))
            out.rename(path)
    print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["data", "vae"])
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    (unpack if args.action == "data" else convert_vae)(args.directory)
