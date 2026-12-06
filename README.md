# Dynamics-Supervised Continuous Action Learning

DSAL learns to predict continuous actions from demonstrations. A tracking law supplies a
closed-form training target at each queried time. At inference, the action head predicts a
chunk of actions in one forward pass.

![A manipulation demonstration, its analytical action targets and their use in training](assets/teaser.png)

## Train a policy and run it in simulation

| Policy | Configurations | Training, checkpoint loading and rollout |
| --- | --- | --- |
| Visuomotor | Image-conditioned DSAL policy | [Visuomotor guide](visuomotor/README.md) |
| Vision-language-action | π₀.₅ with a small DSAL head or a full-size action expert, with pretrained or random expert initialization for the latter | [π₀.₅ guide](vla/README.md) |
| World-action model | ImageWAM with a small or full-size DSAL expert, including InternData-A1 initialization | [ImageWAM guide](imagewam/README.md) |

Start with the guide for your architecture. Each uses its own software environment and
specifies the public demonstrations and base model assets it requires. Supply a local
checkpoint from training to the inference command in that guide.
[Simulator and visuomotor data setup](docs/simulation.md) covers LIBERO installation,
camera assets and HDF5 conversion.

## Simulation results

Success rates (%) at the final training checkpoint. Visuomotor values are the mean and
sample standard deviation across three training seeds. The remaining rows report one
training seed per configuration.

| Architecture | DSAL configuration | LIBERO | LIBERO-Plus |
| --- | --- | ---: | ---: |
| Visuomotor | 24M, 50 demonstrations per task | 94.08 ± 1.04 | 61.44 ± 1.00 |
| π₀.₅ | Small head | 93.25 | 76.69 |
| π₀.₅ | Full expert, pretrained | 95.75 | 80.78 |
| π₀.₅ | Full expert, random initialization | 89.00 | 72.16 |
| ImageWAM | Small head | 98.20 | 91.33 |
| ImageWAM | Full expert | 98.20 | 85.96 |
| ImageWAM | Full expert, InternData-A1 initialization | 99.60 | 86.35 |

Per seed, the standard benchmark comprises 800 episodes for visuomotor, 400 for π₀.₅
and 1,000 for ImageWAM. LIBERO-Plus comprises 1,200 instances for visuomotor and 2,008
for π₀.₅ and ImageWAM. Compare results within each protocol.

## License

DSAL source code is provided under [Apache-2.0](LICENSE), subject to the third-party
notices accompanying the individual components. Datasets, pretrained weights and
the paper figure are separate assets.
