# When Timing Becomes a Weapon — Code and Reference Implementation

Anonymized artifact for triple-blind review. This repository accompanies the
submission *"When Timing Becomes a Weapon: Strategic Temporal Adversaries
against Temporal-Decay Differential Privacy in Federated Graph Fraud
Detection."* It contains everything needed to reproduce the attack, the
defenses, and every figure and table in the paper.

> **Reviewer note.** No author, affiliation, or funding information appears in
> this repository. Please do not attempt to deanonymize it.

---

## TL;DR

A temporal-decay differential-privacy mechanism publishes a decay kernel
`K(d) = exp(-alpha*d)` and scales per-node noise to a temporal sensitivity
`S(v,t)`. A *strategic temporal adversary* cannot change which transactions it
makes, only **when**: by clustering its timestamps near the evaluation instant
`t*`, it inflates `S` on its own accounts and buries the fraud signal at a fixed
privacy budget. We model this as a Stackelberg game with a closed-form follower
best response, prove the induced noise is unbounded in the attack budget, show
the obvious fix (randomizing the rate) is strictly worse, and give a
bounded-sensitivity defense with an unconditional, runtime-verifiable guarantee
plus a private-scale release that restores sound `(epsilon, delta)`-DP.

One command reproduces the headline result:

```bash
python main.py --config config.yaml --protocol vulnerability_study
```

---

## Repository layout

| File | Role |
|------|------|
| `main.py` | Single CLI entry point. Dispatches to a protocol or regenerates figures/tables. Start here: `python main.py --help`. |
| `config.yaml` | Master configuration: datasets, model, privacy mechanisms, adversary, federation, and the per-protocol experiment grids. |
| `privacy.py` | The four privacy mechanisms: Standard Gaussian, Temporal Neighborhood Privacy (TNP), its randomized-rate variant, and the Bounded mechanism (the defense). |
| `adversary.py` | The strategic temporal adversary: the convex KL-stealth program, its closed-form tilted solution `x* ∝ p·exp(c/λ*)`, the one-dimensional bisection for `λ*`, and the oblivious / greedy / optimal-gray-box / white-box knowledge hierarchy. |
| `game.py` | The Stackelberg leader–follower game tying the mechanism to the adversary; computes `V(τ)`, `V0`, the inflation ratio, and the checks behind Theorem 1 (vulnerability) and Theorem 2 (robustness). |
| `models.py` | The temporal graph detector (per-node memory + continuous-time attention) and the static GCN/GAT references. |
| `federated.py` | The federated training loop and the Byzantine-robust aggregator (coordinate-wise trimmed mean with spectral outlier filtering), composed with the privacy layer. |
| `data.py` | Dataset loading, the temporal 70/15/15 split, and the Dirichlet non-IID client partition. |
| `experiments.py` | The protocol implementations (the `PROTOCOLS` registry); runs each protocol and writes results as JSON. |
| `analysis.py` | Reads the saved JSONs and regenerates every figure and table in the paper. |
| `bounded_tnp_ptr_reference.py` | A self-contained, dependency-light reference for the privacy argument: it demonstrates why the data-dependent bounded scale is not `(epsilon, 1e-5)`-DP on its own and implements the sound private-scale (PTR) construction of Lemma 1 / Proposition 2. Runs standalone. |

---

## Requirements

- Python 3.10+
- PyTorch (CUDA build recommended for the federated protocols)
- PyTorch Geometric and `torch-scatter`
- NumPy, PyYAML, Matplotlib

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torch_geometric torch_scatter numpy pyyaml matplotlib
```

The only protocol that needs no GPU is `defender_pareto` (pure analysis); the
rest train federated models and benefit from a GPU.

---

## Data

The benchmarks are configured under the `datasets:` block of `config.yaml` and
loaded by `data.py`. The study centers on **Ethereum-S** (a real Ethereum
transaction graph: 1.3M accounts, 6.8M directed transfers, 2.10% fraud), with
larger Bitcoin/Ethereum graphs available for scale checks. Place the raw graph
files in the directory named by each dataset entry in `config.yaml` and select
the active dataset with `dataset: "ethereum_s"` (or override with `--dataset`).
All graphs are public transaction-graph benchmarks; no proprietary data is
required.

---

## Quick start

Pipeline smoke test (no GPU, finishes in seconds):

```bash
python main.py --config config.yaml --protocol defender_pareto
```

List every protocol with a one-line description:

```bash
python main.py --help-protocols
```

---

## Reproducing the paper

Each paper claim maps to one protocol. Run any of them with
`python main.py --config config.yaml --protocol <name>`.

| Protocol | Reproduces | Paper claim |
|----------|-----------|-------------|
| `vulnerability_study` | Fig. 3(a,b), Table III | RQ1 — the attack collapses temporal-decay privacy; theory tracks empirics (Theorem 1). |
| `naive_defense_fails` | Fig. 3(a) (randomized curve), Table IV (RandomizedTNP row) | RQ2 — randomizing the decay rate is strictly worse (Proposition 1). |
| `mechanism_comparison` | Table IV, Table V | Headline comparison at `B=500`; cost of a sound `(epsilon, delta)` guarantee (RQ5). |
| `defense_evaluation` | Fig. 3(c), Table III (Bounded column) | RQ3 — the bounded mechanism holds; runtime check of Theorem 2 (0/150 violations). |
| `defender_pareto` | Fig. 4(a) | RQ4 — choosing the cap `S_cap`; the knee at `S_cap=4` (no GPU). |
| `byzantine_x_adversary` | Fig. 4(b) | RQ6 — the timing defense composes with Byzantine-robust aggregation. |
| `scaling` | scaling check vs. number of clients | Supplementary; supports the linear-in-`m` remark in §VII. |
| `ablation_study` | §VI-H ablation | Encoder and aggregator ablation on the clean model. |

Run the full pivot suite in canonical paper order:

```bash
python main.py --config config.yaml --protocol all
```

Regenerate every figure and table from the saved JSON results:

```bash
python main.py --analyze --results-dir results/ --output-dir paper/artifacts/
```

The standalone privacy reference (no training, no GPU):

```bash
python bounded_tnp_ptr_reference.py
```

---

## Key configuration

All knobs live in `config.yaml`; the values below are the paper's operating
point.

| Setting | Key | Value |
|---------|-----|-------|
| Privacy budget | `privacy.epsilon_total`, `privacy.delta` | `1.0`, `1e-5` |
| Decay rate | `privacy.tnp.decay_alpha` | `0.1` |
| Sensitivity cap | `privacy.bounded.sensitivity_cap` | `4.0` |
| Attack budget | `adversary.transaction_budget` | `500` (swept `0–2000`) |
| Stealth budget | `adversary.stealth_kl_budget` | `0.20` |
| Time bins | `adversary.num_time_bins` | `256` |
| Federation | `federated.num_clients` / `num_rounds` / `local_epochs` / `client_fraction` | `10` / `50` / `3` / `0.8` |
| Non-IID split | `federated.partition.alpha` | Dirichlet `0.5` |
| Byzantine fraction | (grid) | `beta ≤ 0.30` |
| Cap sweep (Fig. 4a) | `experiments.*.s_cap_grid` | `{0.5,1,2,4,8,16,32}` |
| Private-scale split | scale vs. embedding | `epsilon_1=0.2`, `epsilon_2=0.8` |

---

## Reproducibility

- **Seeds.** Each experiment is repeated over a fixed seed list
  (`evaluation.seeds: [42,123,456,789,1024]`); the headline sweeps use three
  seeds and report mean ± standard deviation.
- **Significance.** Paired t-tests with Bonferroni correction at adjusted level
  `0.01`; shaded bands in Fig. 3 are 95% intervals over seeds.
- **Hardware.** The reported runs used four RTX 3090 GPUs; results are
  hardware-independent up to floating-point nondeterminism. `defender_pareto`
  and `bounded_tnp_ptr_reference.py` run on CPU.
- **Determinism.** Mechanism and adversary RNGs are seeded separately
  (`privacy.rng_seed`, `adversary.rng_seed`).

---

## License

The code is released under a permissive open-source license. The `LICENSE`
file is omitted from this anonymized snapshot to preserve triple-blind review
and will accompany the public release.

## Citation

Citation details are withheld for triple-blind review and will be added on
publication.
