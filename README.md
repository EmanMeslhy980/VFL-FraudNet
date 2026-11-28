# VFL-FraudNet

**Does Vertical Federated Learning Help Healthcare Provider Fraud Detection? An Empirical Study of Gains, Robustness and Privacy Costs**

Eman M. Mohamed and Ahmed S. Sakr, Faculty of Computers and Information, Menoufia University, Egypt.

This repository holds the code, notebook and per-seed results behind the paper. It is an **empirical evaluation** of vertical federated learning (VFL) for ranking healthcare providers by fraud risk. It is not a deployed system and not a new architecture.


## What the project does

VFL-FraudNet is a split-learning design with three parties that hold **different features of the same providers**:

| Party | Role | Features |
|---|---|---|
| Insurer | Active, holds the labels | 12 (beneficiary profile from enrolment records) |
| Inpatient network | Passive | 18 (aggregates over inpatient claims) |
| Outpatient network | Passive | 16 (aggregates over outpatient claims) |

Each party trains a local bottom model and sends only a 192-dimensional embedding to the insurer. The insurer runs a transformer top model, computes the loss and returns gradients with respect to the embeddings. Raw features never leave their owner.

The data are the public Kaggle *Healthcare Provider Fraud Detection Analysis* benchmark (5,410 providers, 9.4% flagged `PotentialFraud`). **The vertical partition is simulated** from the source files; it does not describe a real insurer or consortium. The flags are treated as "potential fraud", not adjudicated fraud.

## Components

- **Split learning (VFL):** embedding-level aggregation, no weight averaging. Variants: transformer top, MLP top, fully linear (vertical logistic regression).
- **Risk-adaptive gate:** optional re-weighting of the bottom-model embedding. In our experiments it gives no ranking gain.
- **Zero-trust embedding check:** the insurer compares each passive party's embedding batch with robust (median/MAD) statistics of that party's earlier batches and masks outliers. It flags noise and scaling attacks, does not recover accuracy, and cannot detect record misalignment.
- **Horizontal reference:** FedAvg with 10 clients, with a norm filter, Multi-Krum, or both, tested against clients that send updates scaled by -5. Krum-type rules apply to this horizontal setting only.
- **Gradient perturbation:** Gaussian noise on the returned gradients, tested against single-epoch and multi-epoch label-inference attacks.
- **Differential privacy:** provider-record-level DP on passive-party features (clipped and noised embeddings plus DP-SGD on the bottom models), accounted with the Opacus RDP accountant (sampling rate 1, no amplification). The epsilon values are per passive party and are not a patient-level guarantee.

## Main results (five seeds unless stated)

- VFL improves ROC-AUC by **0.042** (95% CI 0.033-0.053) over an insurer-only network, and by 0.036 over insurer-only logistic regression. It reaches 0.932 and is not significantly different in ROC-AUC from a centralised neural network (0.931). PR-AUC gains do not survive multiplicity correction.
- Almost all of the gain comes from the inpatient network; a single inpatient claim count recovers about 60% of it. A vertical logistic regression matches the transformer in ROC-AUC.
- Class weighting flags about 21% of providers at natural prevalence. The gate does not improve ranking.
- Gaussian gradient perturbation only partly reduces label leakage (attacker AUC 0.862 to 0.800 at sigma_g = 1), and averaging gradients over 20 epochs removes most of that reduction in a simplified three-seed audit.
- Provider-record-level DP (epsilon 16 to 1, three seeds) leaves no measurable advantage of federation.
- A centralised proxy analysis on CMS Part B data with OIG exclusion labels again finds one billing partner carrying most of the gain; provider specialty alone explains 40-49% of it.

Trained models are triage tools for human review, not for automated sanctions.

## Repository contents

- `vfl_fraudnet_v2.py`: the implementation.
- `VFL_FraudNet_RunAll.ipynb`: notebook that regenerates every table of Section 6 of the paper on the Kaggle data.
- Per-seed results, configuration and reproducibility scripts.
- Loader and scripts for the CMS/LEIE experiment and its per-seed results.

## Reproducing

1. Download the Kaggle dataset *Healthcare Provider Fraud Detection Analysis* (CC0 1.0) and place the training files where the notebook expects them.
2. Install the requirements. The reported runs used Python 3.13, PyTorch 2.14.1 (CUDA 13.0), scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3 and Opacus 1.6.0, on a Tesla T4 GPU.
3. Run `VFL_FraudNet_RunAll.ipynb`. Seeds are 42, 123, 456, 789 and 1011. Runs use deterministic algorithms in warn-only mode, and repeating a run with the same seed on the same GPU gave identical metrics.



## Citation

If you use this code, please cite the paper (add the final reference here once published).

## License

Code: MIT. The Kaggle dataset is CC0 1.0. The CMS/LEIE-derived labels follow their own licence (CC BY-NC 4.0) and are not included.
