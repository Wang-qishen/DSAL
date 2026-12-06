# LIBERO setup

The model guides specify the Python environment for each policy. Use that environment for
training. When a model guide pins a specific simulator checkout, use that revision. For a local rollout, install the simulator in the environment that hosts the
simulator process. Instructions below assume Linux and a shell at the root of this repository.

For a dedicated simulator-only client, create a Python 3.10 environment first. An
existing model environment with PyTorch can use the simulator directly.

```bash
python3.10 -m venv .venv-simulator
source .venv-simulator/bin/activate
python -m pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cpu
```

## Environment and assets

Set `DSAL_STORAGE` to a writable directory with room for the datasets, base weights,
checkpoints and caches. Set `DSAL_EXTERNAL` to a directory for upstream code.

```bash
export DSAL_STORAGE="$PWD/datasets"
export DSAL_EXTERNAL="$PWD/external"
mkdir -p "$DSAL_STORAGE" "$DSAL_EXTERNAL"
export HF_HUB_CACHE="$DSAL_STORAGE/hub"
export MUJOCO_GL=egl
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$DSAL_EXTERNAL/LIBERO"
git -C "$DSAL_EXTERNAL/LIBERO" checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python -m pip install 'numpy<2' 'robosuite==1.4.1' 'mujoco==2.3.5' 'bddl==1.0.1' \
    'gym==0.25.2' future thop easydict cloudpickle transforms3d PyYAML 'opencv-python-headless<4.12'
python -m pip install --no-deps -e "$DSAL_EXTERNAL/LIBERO"
export PYTHONPATH="$DSAL_EXTERNAL/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$DSAL_STORAGE/config-standard"
python -m data.configure_libero --checkout "$DSAL_EXTERNAL/LIBERO" \
    --datasets "$DSAL_STORAGE" --config-dir "$LIBERO_CONFIG_PATH"
```

Use a system EGL driver for headless rendering. For CPU rendering, install Mesa's OSMesa
libraries and set both `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa` before importing
MuJoCo. On a Linux host using Mesa's EGL software renderer, an alternative is:

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
```

The original LIBERO initial-state files contain Python pickles. Use trusted copies from
the pinned checkout. With PyTorch 2.6 and newer, a simulator that calls `torch.load` without
specifying `weights_only` may need `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for that **simulator process**.

## Select LIBERO-Plus

LIBERO-Plus uses the same Python import name as LIBERO. In the simulator shell, put
the [Plus checkout](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182)
first on the Python path and generate a separate configuration. Run the patch command once
in the fresh checkout.

```bash
git clone https://github.com/sylvestf/LIBERO-plus.git "$DSAL_EXTERNAL/LIBERO-plus"
git -C "$DSAL_EXTERNAL/LIBERO-plus" checkout 4976dc30028e805ff8094b55501d532c48fec182
git -C "$DSAL_EXTERNAL/LIBERO-plus" apply "$PWD/data/libero_plus_image.patch"
export PYTHONPATH="$DSAL_EXTERNAL/LIBERO-plus${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$DSAL_STORAGE/config-plus"
python -m data.configure_libero --checkout "$DSAL_EXTERNAL/LIBERO-plus" \
    --datasets "$DSAL_STORAGE" --config-dir "$LIBERO_CONFIG_PATH"
python -m pip install Wand scikit-image
```

Install the ImageMagick system library for Wand and follow [LIBERO-Plus asset
setup](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182#readme)
for its additional scene assets. The BDDL definitions, initial states, assets and
Python package must belong to the same benchmark.

## Visuomotor training data

Download the four suites from the [official demonstrations](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets).
The converter uses the original OSC commands, measured end-effector poses, camera frames
and language instructions. Run in the [visuomotor environment](../visuomotor/README.md).

```bash
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset \
    --revision f13aa24a3da8c43c7225569f28c562979fa0e35a \
    --include 'libero_object/*.hdf5' 'libero_spatial/*.hdf5' 'libero_goal/*.hdf5' 'libero_10/*.hdf5' \
    --local-dir "$DSAL_STORAGE/libero-hdf5"
python -m data.prepare_visuomotor --raw-root "$DSAL_STORAGE/libero-hdf5" \
    --output "$DSAL_STORAGE/visuomotor.zarr"
```

The default processes 50 demonstrations for each of 40 tasks. Each action row stores a
virtual end-effector target in a fixed orientation frame and a five-step gripper transition.
A task ID selects its frozen, normalized CLIP embedding. The output Zarr is self-contained.
For offline preparation use `--clip-path` with an OpenAI CLIP ViT-B/32 snapshot containing
the tokenizer and safetensors weights. The [VLA](../vla/README.md) and
[ImageWAM](../imagewam/README.md) guides describe their own public training data formats.
