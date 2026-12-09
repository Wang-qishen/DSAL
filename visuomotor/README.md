# Visuomotor policy

The policy conditions on eight 128 × 128 agent-view images, the corresponding end-effector states and a frozen CLIP text embedding. During training, each observation window supplies eight random continuous-time action labels. During rollout, the policy predicts eight virtual pose and gripper targets in parallel via a batched forward pass at 20 Hz. A closed-loop operational-space controller tracks each pose from the current simulator state.

## Install and prepare LIBERO

Start from the root of this repository. The reference environment uses Linux, Python 3.10, PyTorch 2.5.1 and torchvision 0.20.1. The commands below install the CUDA 12.1 build.

```bash
python3.10 -m venv .venv-visuomotor
source .venv-visuomotor/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r visuomotor/requirements.txt
```

Follow the [simulation and data guide](../docs/simulation.md) to install LIBERO and prepare the joint, four-suite Zarr dataset from the public demonstration HDF5 files. The examples below assume the resulting file tree is `$DSAL_STORAGE/visuomotor.zarr`.

## Train

```bash
python -m visuomotor.train --data "$DSAL_STORAGE/visuomotor.zarr" \
    --output "$DSAL_STORAGE/runs/visuomotor-42" --capacity 24M --demos 50 --seed 42
```

The main configuration uses 50 demonstrations per task, 100 epochs, batch size 32 and a 24M action network. For the other two training seeds, repeat the command with `--seed 0` or `--seed 1` and a new output directory. Keep the same data across seeds.

| Training option | Choices | Interpretation |
| --- | --- | --- |
| `--capacity` | `1.5M`, `6M`, `12M`, `24M`, `48M` | Approximate parameters in the condition projection and action head, excluding ResNet-18 |
| `--demos` | `5`, `10`, `20`, `30`, `50` | Select the first K demonstrations of each task in their original order |
| `--stream-images` | flag | Read images from disk as needed when host RAM is limited |

Across the four suites, the 50-demo setting selects 2,000 episodes. The final selected episode is held out. The remaining trajectories provide 336,392 training windows, or 10,512 complete batches per epoch. Normalization uses the selected demonstrations. All seeds use the same deterministic sequence of NumPy shuffle permutations, seeded with zero. The per-run training seed controls model initialization and the independent random streams used to draw continuous times and initial-action perturbations.

The trainer saves portable EMA inference checkpoints at epochs 1, 2, 4, 6, 8, every tenth epoch, and the final epoch. Each file includes the model weights, dimensions, normalization, and task-language table. A checkpoint can be moved to another machine and used for inference without the training Zarr.

## Load and run a task

With the standard LIBERO simulator configured, run the first spatial task from its first fixed initial state.

```bash
python -m visuomotor.infer --checkpoint "$DSAL_STORAGE/runs/visuomotor-42/epoch-100.pt" \
    --suite libero_spatial --task 0 --initial-state 0
```

The four suite names are `libero_spatial`, `libero_object`, `libero_goal`, and `libero_10` (Long). Task and initial-state indices start at zero. The CLI prints the outcome and executed control steps. Use `--device cpu` to run the network on CPU. A functional off-screen renderer is still needed.

For a perturbed instance, activate the LIBERO-Plus checkout and its matching assets as described in the [simulation guide](../docs/simulation.md). The guide includes the [128-pixel image patch](../data/libero_plus_image.patch) used at the pinned Plus revision.

```bash
python -m visuomotor.infer --checkpoint "$DSAL_STORAGE/runs/visuomotor-42/epoch-100.pt" \
    --plus --suite libero_10 --task 0 --initial-state 0
```

For integration in a simulation loop, `visuomotor.checkpoint.load_checkpoint(path, device)` returns a policy in evaluation mode and its task table. Pass channel-first uint8 images `[B, 8, 3, 128, 128]`, physical states `[B, 8, 8]` and CLIP embeddings `[B, 8, 512]` to `policy.predict`. It returns continuous physical targets `[B, 8, 7]`. Start each episode with `previous=None`. After executing a full chunk, pass its last target as `previous` for the next prediction. The [simulation loop](infer.py) shows the frame conversion, gripper threshold, tracking controller and episode termination.
