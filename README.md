<div align="center">

# Dynamics-Supervised Continuous Action Learning

**Qishen Wang**<sup>1,2</sup>, **Jisong Cai**<sup>3,2</sup>, **Yitian Liu**<sup>3</sup>, **Zanxin Chen**<sup>3,2</sup>, **Hengtao Li**<sup>4</sup>,<br>
**Pengxiang Ding**<sup>5</sup>, **Dahua Lin**<sup>6</sup>, **Weinan Zhang**<sup>3,2</sup>, **Feng Zhao**<sup>1,&dagger;</sup>, **Yao Mu**<sup>3,2,&dagger;,&ddagger;</sup>

<sup>1</sup>University of Science and Technology of China &nbsp;&middot;&nbsp;
<sup>2</sup>Shanghai AI Laboratory &nbsp;&middot;&nbsp;
<sup>3</sup>Shanghai Jiao Tong University<br>
<sup>4</sup>The Hong Kong University of Science and Technology (Guangzhou) &nbsp;&middot;&nbsp;
<sup>5</sup>Zhejiang University &nbsp;&middot;&nbsp;
<sup>6</sup>The Chinese University of Hong Kong

<sup>&dagger;</sup>Corresponding authors &nbsp;&nbsp; <sup>&ddagger;</sup>Project leader

[![arXiv](https://img.shields.io/badge/arXiv-2612.14443-b31b1b.svg)](https://arxiv.org/abs/2612.14443)
[![Hugging Face](https://img.shields.io/badge/Checkpoints-Hugging%20Face-ffd21e.svg?logo=huggingface&logoColor=black)](https://huggingface.co/shmooWang/DSAL)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

</div>

<p align="center">
  <img src="assets/teaser.png" alt="Overview of Dynamics-Supervised Continuous Action Learning (DSAL)" width="100%">
</p>

## Overview

Robot imitation learning typically supervises discrete action samples, whereas physical execution is a continuous dynamical process. This motivates two progressive core scientific questions:

1. *Is the continuous dynamical evolution of actions in physical time a more fundamental and effective object of learning than discrete action samples?*
2. *If continuous action dynamics serves as the object of learning, at which level of action learning should continuous-time inductive bias be placed?*

Existing continuous action learning places continuity at either the **representation level**—restricting expressiveness to prescribed function families such as splines or neural implicit fields—or the **generation level**, where sequential numerical integration along physical time incurs latency and error accumulation.

We propose **Dynamics-Supervised Continuous Action Learning (DSAL)**, positing continuous dynamical evolution as a more fundamental learning object and placing continuous-time inductive bias at the **supervision level** for the first time. Modeling continuous action evolution with an ordinary differential equation:

$$\frac{da(t)}{dt} = \dot{\gamma}(t) + k(\gamma(t) - a(t)), \quad a(s) = a_s,$$

DSAL uses its closed-form analytic solution to construct integration-error-free supervision targets at arbitrary query times $t \ge s$:

$$a(t) = \gamma(t) + e^{-k(t-s)}[a_s - \gamma(s)].$$

This simultaneously removes representation-level basis constraints and generation-level sequential integration, enabling general policies—across visuomotor networks, vision-language-action (VLA) models, and world action models (WAMs)—to learn the continuous-time solution map and generate future action chunks **in parallel via a batched forward pass**.

<p align="center">
  <img src="assets/paradigm.png" alt="Comparison of representation-level, generation-level, and supervision-level continuous action learning" width="100%">
</p>

## Key Highlights

- **Strongest Accuracy & Distribution-Shift Generalization**: Across visuomotor, VLA (π₀.₅), and WAM (ImageWAM) architectures in simulation, DSAL achieves up to **99.60%** on standard LIBERO and **91.33%** on LIBERO-Plus, improving mean visuomotor success rate under distribution shift by **+19.00 percentage points** over the explicit ODE baseline (**61.44%** vs. 42.44%).
- **Faster Training & Parallel Inference**: Cuts visuomotor training compute cost by **48.6%** and accelerates action-head inference by **8.93&times;&ndash;12.56&times;** across all three policy architectures.
- **Data Efficiency, Parameter Efficiency & Smoothness**: Leads explicit ODE by **+13.13 percentage points** with only 5 demonstrations per task, sustains **93.04%** success rate with a 1.5M action module, and produces the smoothest closed-loop trajectories.
- **Real-Robot Validation**: On a real-robot platform across four manipulation tasks, DSAL improves mean task success rate by **+20.00 percentage points** for the visuomotor policy (**5.64&times;** speedup) and **+17.50 percentage points** for the WAM (**4.06&times;** speedup) with markedly lower jerk, alongside consistent gains on VLA. *(This repository releases the simulation training/inference codebase and checkpoints across all three architectures.)*

## Best Simulation Results

| Policy Family | Flagship Configuration | LIBERO (%) | LIBERO-Plus (%) | Guide |
| --- | --- | ---: | ---: | --- |
| **Visuomotor** | 24M, 50 demos/task (3 seeds) | **94.08 &plusmn; 1.04** | **61.44 &plusmn; 1.00** | [Visuomotor guide](visuomotor/README.md) |
| **π₀.₅ (VLA)** | Full action expert (pretrained) | **95.75** | **80.78** | [π₀.₅ guide](vla/README.md) |
| **ImageWAM (WAM)** | Full action expert (InternData-A1) | **99.60** | 86.35 | [ImageWAM guide](imagewam/README.md) |
| **ImageWAM (WAM)** | Small action head | 98.20 | **91.33** | [ImageWAM guide](imagewam/README.md) |

## Pretrained Checkpoints & Quick Start

All **33 final simulation checkpoints** (27 Visuomotor checkpoints spanning capacities, demonstration counts, and 3 seeds; 3 π₀.₅ VLA variants; and 3 ImageWAM variants) are hosted on Hugging Face: **[`shmooWang/DSAL`](https://huggingface.co/shmooWang/DSAL)**.

1. **Simulator & data setup**: Follow [docs/simulation.md](docs/simulation.md) for LIBERO / LIBERO-Plus installation, rendering, and visuomotor Zarr conversion.
2. **Architecture-specific training & rollout**: Follow the dedicated guide for [Visuomotor](visuomotor/README.md), [π₀.₅ VLA](vla/README.md), or [ImageWAM](imagewam/README.md).
3. **Run the main visuomotor checkpoint**:

```bash
export DSAL_WEIGHTS="$PWD/checkpoints"
hf download shmooWang/DSAL visuomotor/24M/50-demos/seed-42/model.pt \
    --local-dir "$DSAL_WEIGHTS"
python -m visuomotor.infer \
    --checkpoint "$DSAL_WEIGHTS/visuomotor/24M/50-demos/seed-42/model.pt" \
    --suite libero_spatial --task 0 --initial-state 0
```

## Citation

If you find DSAL useful in your research, please consider citing:

```bibtex
@article{wang2026dsal,
  title   = {Dynamics-Supervised Continuous Action Learning},
  author  = {Wang, Qishen and Cai, Jisong and Liu, Yitian and Chen, Zanxin and Li, Hengtao and Ding, Pengxiang and Lin, Dahua and Zhang, Weinan and Zhao, Feng and Mu, Yao},
  journal = {arXiv preprint arXiv:2612.14443},
  year    = {2026}
}
```

## Acknowledgements

This codebase builds upon and benefits from several open-source projects and pretrained models:

- [ODE Policy](https://github.com/NTUMARS/ODE-POLICY) for the LIBERO visuomotor utilities, virtual-target pose formulation, and cross-architecture integration references.
- [openpi](https://github.com/Physical-Intelligence/openpi) for the π₀.₅ VLA framework, pretrained weights, and LIBERO dataset pipeline.
- [ImageWAM](https://github.com/yuyangalin/ImageWAM) (along with [FLUX.2](https://github.com/black-forest-labs/flux2) and [Qwen3](https://huggingface.co/Qwen/Qwen3-4B)) for the world action model backbone and pretrained assets.

Detailed component-level attributions and upstream license notices are provided in [NOTICE](NOTICE), [vla/README.md](vla/README.md), and [imagewam/THIRD_PARTY_NOTICES.md](imagewam/THIRD_PARTY_NOTICES.md).

## License

DSAL source code is released under the [Apache-2.0 License](LICENSE), subject to the third-party notices accompanying individual components. Datasets, pretrained base weights, and paper figures remain subject to their respective upstream terms.
