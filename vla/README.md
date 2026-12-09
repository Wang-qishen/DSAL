# DSAL for π₀.₅ on LIBERO

The three recipes share a pretrained π₀.₅ visual-language backbone. All trainable parameters, including that backbone, are fine-tuned. Each model predicts eight virtual pose targets and gripper commands in parallel via a batched forward pass.

| `--head` | Action head | Initialization |
| --- | --- | --- |
| `small` | Learned VLM readout token, four FiLM blocks and a gripper classifier | New action head |
| `full-pretrained` | Full π₀.₅ action expert, with a token for each query time | Pretrained backbone and expert |
| `full-random` | Same full expert architecture | Pretrained backbone, newly initialized expert and action/time projections |

## Install the model environment

Run from the DSAL repository root on Linux with Git, uv and Python 3.11. Set `DSAL_WORK` to a writable directory with space for the dataset, caches, base weights and training checkpoints. The commands below use Bash. Keep `DSAL_ROOT`, `OPENPI_ROOT` and `PYTHONPATH` set in each shell.

```bash
export DSAL_ROOT="$PWD"
export DSAL_WORK="$HOME/dsal-work"
export OPENPI_ROOT="$DSAL_WORK/openpi"
export HF_LEROBOT_HOME="$DSAL_WORK/lerobot"
export OPENPI_DATA_HOME="$DSAL_WORK/cache/openpi"
export HF_DATASETS_CACHE="$DSAL_WORK/cache/datasets"
export JAX_COMPILATION_CACHE_DIR="$DSAL_WORK/cache/jax"
export PYTHONPATH="$DSAL_ROOT/vla${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$DSAL_WORK"
bash "$DSAL_ROOT/vla/setup_openpi.sh" "$OPENPI_ROOT"
(cd "$OPENPI_ROOT" && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11)
source "$OPENPI_ROOT/.venv/bin/activate"
```

The setup script checks out openpi at commit `215abfb217dbac7d5f1273282331b9b1866c0479` and applies the included integration patch. The patch passes virtual-target fields through the observation and data loader and saves checkpoints by completed update count. The upstream lockfile pins JAX, Flax, Orbax and LeRobot.

## Prepare demonstrations

Download the four-suite LeRobot conversion at the specified revision into LeRobot's dataset layout. This step reads the demonstrated state and delta commands and creates aligned pose targets, per-episode starts, validity boundaries and normalization statistics. The conversion checks that tracking each derived target reproduces the demonstrated control commands.

```bash
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

repo = "physical-intelligence/libero"
snapshot_download(repo, repo_type="dataset",
                  revision="a4336d589d589045d1c56423ffdf3b88a0e19b1f",
                  local_dir=Path(os.environ["HF_LEROBOT_HOME"]) / repo)
PY

python -m dsal_vla.prepare \
  --dataset-root "$HF_LEROBOT_HOME/physical-intelligence/libero" \
  --out-dir "$DSAL_WORK/assets"
```

Preparation creates `targets.npz` and `physical-intelligence/libero/norm_stats.json` inside the assets directory. A cached row must match the source episode and frame index when loaded. Episode ends mask future queries. Each training example draws eight independent continuous query times inside the valid action interval. At execution the queries use a fixed 20 Hz grid.

## Train

The paper recipe uses one eight-GPU node, FSDP across all eight devices, global batch size 384 and seed 42. AdamW uses a 100-update warmup to 0.00005 and a cosine schedule with a 7,120-update decay horizon. Training finishes after 2,136 updates (three epochs of 712 batches), retaining a checkpoint every 356 updates. The default initialization downloads `gs://openpi-assets/checkpoints/pi05_base/params`. To use an existing local copy, add `--base-params /path/to/pi05_base/params`.

```bash
python -m dsal_vla.train --head small \
  --assets "$DSAL_WORK/assets" --output "$DSAL_WORK/checkpoints"
```

For either full-capacity recipe, pass the corresponding `--head` from the table. Add `--resume` with the same recipe and output directory to continue an interrupted training run. Checkpoint directories have the form `$DSAL_WORK/checkpoints/dsal-pi05-<head>/libero/<completed-updates>/`.

## Load a local checkpoint and run inference

Start the model server from the model environment. Point it at a complete update directory containing `params/` and `assets/physical-intelligence/libero/norm_stats.json`. The loader restores the saved JAX parameters and reads normalization from that checkpoint. This step also uses openpi's PaliGemma tokenizer, downloaded and cached on first use.

```bash
python -m dsal_vla.serve --head small \
  --checkpoint "$DSAL_WORK/checkpoints/dsal-pi05-small/libero/2136" \
  --host 127.0.0.1 --port 8000
```

In a second shell, activate the [LIBERO simulator environment](../docs/simulation.md). For the π₀.₅ setup, use LIBERO revision `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`, the submodule commit recorded by the pinned openpi repository. Set the same `DSAL_ROOT`, `DSAL_WORK` and `OPENPI_ROOT` paths. Install the simulator dependencies from the shared guide, then select this revision in a separate checkout for the client. The client uses NumPy, SciPy, the LIBERO environment and the websocket interface.

```bash
git -C "$OPENPI_ROOT" submodule update --init third_party/libero
export LIBERO_PI05="$OPENPI_ROOT/third_party/libero"
export LIBERO_CONFIG_PATH="$DSAL_WORK/config-pi05-libero"
python -m pip install --no-deps -e "$LIBERO_PI05"
python -m pip install "$OPENPI_ROOT/packages/openpi-client"
export PYTHONPATH="$LIBERO_PI05:$DSAL_ROOT/vla${PYTHONPATH:+:$PYTHONPATH}"
python "$DSAL_ROOT/data/configure_libero.py" --checkout "$LIBERO_PI05" \
  --datasets "$DSAL_WORK/lerobot" --config-dir "$LIBERO_CONFIG_PATH"
python -m dsal_vla.rollout --suite libero_spatial --task 0 --initial-state 0 --port 8000
```

The default rollout seed is 42. Each invocation runs one task from one initial state, defaulting to index zero for both. The supported suites are `libero_spatial`, `libero_object`, `libero_goal` and `libero_10` (Long). The client rotates both views to match training, conditions on the task prompt, queries once per eight controls, and tracks each target using the current simulated end-effector state. The reference for the next chunk is the last executed target. Each new episode resets this reference.

For a LIBERO-Plus example, select the dedicated Plus environment and assets in [the simulator guide](../docs/simulation.md), apply the [image corruption compatibility patch](../data/libero_plus_image.patch) to that checkout, and add `--plus` to the same rollout command. Specify a native Plus task index. The instruction is read from its BDDL so language perturbations reach the policy.

## Sources

This implementation uses [openpi at the pinned revision](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) and the [LIBERO LeRobot dataset](https://huggingface.co/datasets/physical-intelligence/libero/tree/a4336d589d589045d1c56423ffdf3b88a0e19b1f). The virtual-target pose conversion and FiLM construction are adapted from [ODE Policy](https://github.com/NTUMARS/ODE-POLICY), distributed under the Apache License 2.0. The openpi software uses the Apache License 2.0. Consult the upstream license files, including its [Gemma terms](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/LICENSE_GEMMA.txt), for the components and model weights you obtain there.
