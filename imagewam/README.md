# DSAL with ImageWAM

Train an ImageWAM policy on the four LIBERO simulation suites and use a local checkpoint to predict action chunks. Each training example pairs a current observation with eight continuous query times and analytical pose targets. At inference, the action head predicts 12 pose targets and 12 gripper states in parallel via a batched forward pass, spanning 0.05–0.60 seconds at 20 Hz.

| Configuration | Action prediction | Initialization |
| --- | --- | --- |
| `small` | One context token reads the visual prefix. A FiLM head queries pose at each time. | FLUX.2-klein-base-4B and a FLUX-initialized action reader |
| `full` | Each query time gets its own action token. Tokens attend independently to the same visual prefix. A separate token predicts gripper states. | FLUX.2-klein-base-4B and a FLUX-initialized action expert |
| `full-a1` | Same architecture as `full` | The public ImageWAM InternData-A1 checkpoint supplies the visual backbone and 25 action transformer blocks. LIBERO-specific projections are initialized for the 7-dimensional command and 8-dimensional state. |

## Install

Run the following commands from this `imagewam/` directory in a dedicated Python 3.11 environment. The reference configuration uses PyTorch 2.8.0, CUDA 12.8, eight GPUs supporting bfloat16 and DeepSpeed ZeRO-1. Check that the host driver supports your PyTorch build. For simulation, also install LIBERO and its renderer using the [simulator installation instructions](../docs/simulation.md). The ImageWAM runs used [LIBERO revision 8f1084e](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[data,train,distributed,assets]'
```

## Prepare the public assets

The paths below match the generated configurations. Choose a filesystem with room for the four archives, extracted videos, model assets, and training checkpoints. The dataset and pretrained models retain their upstream terms.

```bash
mkdir -p assets data/archives
git clone https://github.com/black-forest-labs/flux2.git assets/flux2
git -C assets/flux2 checkout 50fe5162777813d869182b139e83b10743caef15
hf download black-forest-labs/FLUX.2-klein-base-4B \
    --revision a3b4f4849157f664bdbc776fd7453c2783562f4d \
    --include 'flux-2-klein-base-4b.safetensors' 'vae/*' --local-dir assets/klein
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c \
    --local-dir assets/qwen3
hf download yuanty/LIBERO-fastwam --repo-type dataset \
    --revision ee018b997c430bb12b5bf3c892d744798c5a2f91 \
    --include 'libero_*_no_noops_lerobot.tar.gz' --local-dir data/archives
python scripts/prepare_assets.py data data
PYTHONPATH=assets/flux2/src python scripts/prepare_assets.py vae assets/klein
```

For `full-a1`, also obtain the public initialization checkpoint:

```bash
hf download yuyangalin/ImageWAM-FLUX.2-4B-InternData-A1-EE model.pt \
    --revision 51a71ed9596ec3b3bae52a08f201fa6125a99814 \
    --local-dir assets/interndata-a1
```

## Prepare training inputs

These steps are shared across all three configurations. The order of the four dataset roots matters. Preparation reads 1,712 episodes comprising 277,713 frames, converts simulator commands to reference poses, and computes normalization statistics. The text cache contains the 40 demonstration instructions. The VAE and Qwen text encoder stay frozen during policy training.

```bash
for expert in small full full-a1; do
    dsal-imagewam init-config "$expert.yaml" --expert "$expert"
done
dsal-imagewam prepare \
    --dataset-dir data/libero_spatial_no_noops_lerobot \
    --dataset-dir data/libero_object_no_noops_lerobot \
    --dataset-dir data/libero_goal_no_noops_lerobot \
    --dataset-dir data/libero_10_no_noops_lerobot \
    --output data/references
dsal-imagewam init-action --config small.yaml --output assets/action-reader.pt --device cpu
dsal-imagewam cache-text --config small.yaml --batch-size 8
```

## Train

Choose one run command. Each configuration has its own output directory. Paths in the YAML are relative to that file. All three configurations jointly fine-tune the visual and action transformers with future-image flow matching and DSAL action supervision. Each uses seed 42, batch size 15 per GPU, eight GPUs, learning rate 0.0001, and 10 epochs (23,150 updates).

```bash
dsal-imagewam train --config small.yaml
# or
dsal-imagewam train --config full.yaml
# or
dsal-imagewam train --config full-a1.yaml
```

Weights are written to `outputs/<expert>/checkpoints/weights/step_*.pt`. To continue an interrupted run with its optimizer, RNG and sampler state, use `--resume outputs/<expert>/checkpoints/state/step_NNNNNN` with the same run configuration. A weights file is also accepted as a warm start.

## Load a checkpoint and run inference

Use the same expert configuration as the checkpoint. The loader verifies the trained tensor shapes, reference metadata and normalization statistics. For inference on another machine, copy the weights, `data/references/{metadata.json,dataset_stats.json}` and the configuration. Set its asset paths to the FLUX.2 source, base model, converted VAE, and text cache or Qwen model on that machine. The paths to training archives and the initializer are only used during preparation or training.

```bash
weights=outputs/full/checkpoints/weights/step_023150.pt
dsal-imagewam rollout --config full.yaml --checkpoint "$weights" \
    --suite libero_spatial --task-id 0 --trials 1 --output rollout.json
```

The rollout starts at saved initial state 0, seeds the simulator with 42, settles for 30 steps, and requests a 256 × 256 image from each camera. It replans after 12 commands. The default maximum is 400 control steps for Spatial, Object, and Goal, and 700 for LIBERO-10. Set `--trials` to select consecutive saved initial states for a given task.

For a LIBERO-Plus task, follow the [Plus simulator setup](../docs/simulation.md), including its [camera-resolution patch](../data/libero_plus_image.patch). Select the corresponding suite and task index and add `--online-text`. The rollout reads its language instruction from the BDDL problem file.

For offline planning supply a NumPy `.npz` containing `agentview_rgb` and `wrist_rgb` (HWC uint8 RGB in the training camera orientation) and `raw_proprio` (8 floats: xyz, axis-angle, and two gripper joints). The optional `dsal_reference` is the most recently executed 6D pose target. The task instruction below is from LIBERO-Spatial.

```bash
dsal-imagewam infer --config full.yaml --checkpoint "$weights" \
    --observation observation.npz --output prediction.npz \
    --instruction "pick up the black bowl between the plate and the ramekin and place it on the plate"
```

The output contains `dsal_targets` with shape `[12, 6]`, `dsal_gripper` with shape `[12]`, `initial_reference`, and `first_live_state_command`. During a rollout the executor converts each subsequent target to a command using the current simulated state. The next chunk starts from the last executed target. Supply `--online-text` with a local Qwen snapshot when using language outside the task cache, including language perturbations in LIBERO-Plus.

The checkpoint argument is a local path. Public initialization assets, upstream copyright notices and source attributions are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
