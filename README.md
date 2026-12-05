# AGMS-Net: Cloud Workload Prediction & SLA-Aware Provisioning

**Major Technical Project (MTP)** — Built on top of **MSCNet** (IEEE TSC 2025) and **SMPM** (IEEE TCC 2024).  
*(Note: `AGMS-Net` is retained provisionally as the project repository name as the research evolved from input-scale gating ablations toward **SLA-Aware Asymmetric Optimization & Cross-Model Cloud Benchmarking**.)*

---

## Overview

Cloud auto-scaling requires accurate long-term workload forecasting where **under-prediction** ($\hat{y} < y$) causes SLA violations and tail-latency spikes, while **over-prediction** ($\hat{y} \ge y$) wastes compute capacity.

This repository tracks the systematic research progression across **Phases 0–4**:
1. **Phase 0 (Baseline Reproduction):** Chunked preprocessing of the 247M-row Alibaba Cluster Trace 2018 (`11,206 × 96` at 1-minute resolution) and full reproduction of `MSCNet`.
2. **Phase 1 & 2 (Architectural Ablations):** Controlled ablation studies of adaptive scale gating (4 variants) and pre-RevIN regime injection (4 variants), establishing that `MSCNet`'s internal self-attention and RevIN normalization already saturate within-channel symmetric MSE capacity—alongside catching and fixing a `metrics.npy` `[MAE, MSE, RMSE]` index-ordering bug.
3. **Phase 3 (SLA-Aware Asymmetric Optimization):** Introduced `SLAAwareLoss` (smooth asymmetric expectile regression) and a cloud evaluation suite (`SVR`, `Shortfall`, `MUP`, `OPR`, `SLACost`), cutting SLA violation rates by **~11 percentage points** and mean shortfall by **26.6%–28.0%** across all horizons.
4. **Phase 4 (Multi-Baseline Benchmarking):** Implemented `DLinear`, `iTransformer`, and `PatchTST` in the unified pipeline and benchmarked `DLinear`, `iTransformer`, and `MSCNet` under both `MSELoss` and `SLAAwareLoss` (`alpha = 2.0`), demonstrating architecture-agnostic SLA gains and `MSCNet + SLAAwareLoss` superiority.

---

## Project Progress

| Phase | Description | Status | Key Outcome |
| :--- | :--- | :---: | :--- |
| **Phase 0** | Reproduce `MSCNet` baseline on Alibaba 2018 | ✅ Complete | Beats paper MSE at $H \in \{24, 48, 72\}$ |
| **Phase 1** | Adaptive Scale Gating in `MSPBlock` (v1–v4) | ✅ Complete (Ablation) | Neutral ($\pm 0.9\%$); `codeEncoder` already weights scales |
| **Phase 2** | Pre-RevIN `RegimeDetector` Injection (v1–v4) | ✅ Complete (Ablation) | Neutral ($\pm 1\text{--}2\%$); fixed `metrics.npy` ordering bug |
| **Phase 3** | **SLA-Aware Asymmetric Loss & Cloud Metrics** | ✅ Complete | **`-11 pp` SVR, `-27.4%` avg shortfall** at $+5.5\%$ MSE |
| **Phase 4** | **Multi-Baseline Benchmark (`DLinear`, `iTransformer`, `MSCNet`)** | ✅ Complete | **12/12 runs improved**; `MSCNet + SLA` achieves lowest SVR & shortfall |
| **Phase 5A** | Post-hoc Safety Margins & Quantile Loss Validation | 🔜 Next | Validate `SLAAwareLoss` vs. $+c$, $+k\sigma_X$, and Pinball loss |
| **Phase 5B** | Cross-Channel Attention ($2 \times 2$ Ablation) | ⬜ Planned | Test multi-scale + inter-machine attention |
| **Phase 6** | Adaptive SLA-Aware Penalty $\alpha(X)$ | ⬜ Planned | Regime-conditioned asymmetric risk weighting |
| **Phase 7** | Trace-Driven Python Autoscaling Simulator | ⬜ Planned | Capacity shortages, excess waste, and scaling cost |
| **Phase 8** | Second Cloud Trace + 3-Seed Validation | ⬜ Planned | Cross-trace generalization & `mean ± std` |

Detailed technical notes and future phase specifications are available in [`docs/RESULTS_AND_ABLATIONS.md`](docs/RESULTS_AND_ABLATIONS.md) and [`docs/FUTURE_ROADMAP.md`](docs/FUTURE_ROADMAP.md).

---

## Key Experimental Results (Alibaba Cluster Trace 2018, $L = 96$)

### Phase 3: `MSCNet` with Standard `MSELoss` vs. `SLAAwareLoss` ($\alpha = 2.0$)

| Horizon ($H$) | P0 MSE | P3 MSE | $\Delta$ MSE | P0 SVR (%) | P3 SVR (%) | $\Delta$ SVR | P0 Shortfall | P3 Shortfall | $\Delta$ Shortfall | P0 SLACost | P3 SLACost |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **24** | `0.4630` | `0.4884` | `+5.5%` | `46.22%` | **`35.36%`** | **`-10.86 pp`** | `0.2546` | **`0.1869`** | **`-26.6%`** | `0.7515` | **`0.6978`** |
| **48** | `0.5638` | `0.6001` | `+6.4%` | `45.44%` | **`34.46%`** | **`-10.98 pp`** | `0.2747` | **`0.1984`** | **`-27.8%`** | `0.9096` | **`0.8481`** |
| **72** | `0.6447` | `0.6738` | `+4.5%` | `46.72%` | **`35.49%`** | **`-11.22 pp`** | `0.3014` | **`0.2197`** | **`-27.1%`** | `1.0544` | **`0.9701`** |
| **96** | `0.7213` | `0.7633` | `+5.8%` | `45.48%` | **`34.27%`** | **`-11.20 pp`** | `0.3101` | **`0.2234`** | **`-28.0%`** | `1.1710` | **`1.0870`** |

Increasing penalty to $\alpha = 3.0$ reduces SVR below 30% (`29.66%` at $H=24$, `28.90%` at $H=96$) and cuts shortfall by `39.7%` and `41.1%` respectively.

### Phase 4: Cross-Model Benchmark (Averaged Across $H \in \{24, 48, 72, 96\}$)

| Model | Avg MSE (`MSE`) | Avg MSE (`SLA`) | $\Delta$ MSE | Avg SVR (`MSE`) | Avg SVR (`SLA`) | $\Delta$ SVR | Avg Shortfall (`MSE`) | Avg Shortfall (`SLA`) | $\Delta$ Shortfall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DLinear`** | **`0.5954`** | `0.5989` | `+0.6%` | `46.36%` | `40.69%` | `-5.66 pp` | `0.2998` | `0.2593` | `-13.5%` |
| **`iTransformer`** | `0.6085` | `0.6468` | `+6.3%` | `45.24%` | `34.93%` | `-10.31 pp` | `0.2827` | `0.2079` | `-26.5%` |
| **`MSCNet`** | `0.5982` | `0.6314` | `+5.5%` | `45.96%` | **`34.90%`** | **`-11.07 pp`** | `0.2852` | **`0.2071`** | **`-27.4%`** |

---

## SLA-Aware Objective & Cloud Metrics

* **Loss Function (`SLAAwareLoss` in `MSCNet_baseline/exp/exp_main.py`):**
  $$\mathcal{L}_{\text{SLA}}(\hat{Y}, Y) = \frac{1}{N} \sum_{i=1}^{N} \left[ 1 + (\alpha - 1)\,\mathbb{I}(\hat{y}_i < y_i) \right](\hat{y}_i - y_i)^2$$
  Under-prediction ($\hat{y}_i < y_i$) is penalized $\alpha$ times more heavily than over-prediction, targeting the smooth upper expectile $\tau = \frac{\alpha}{\alpha + 1}$ ($\tau = 0.667$ at $\alpha = 2.0$).

* **Cloud Evaluation Suite (`sla_metric` in `MSCNet_baseline/utils/metrics.py`):**
  * **SVR (%)**: Percentage of timesteps with $\hat{y}_i < y_i$
  * **Shortfall**: Unconditional mean under-prediction $\text{mean}(\max(0, y_i - \hat{y}_i))$
  * **MUP**: Conditional mean under-prediction $\text{mean}(y_i - \hat{y}_i \mid \hat{y}_i < y_i)$
  * **OPR**: Mean over-provisioning $\text{mean}(\max(0, \hat{y}_i - y_i))$
  * **SLACost**: Asymmetric squared cost evaluated at weight $\alpha$

---

## Dataset

* **Alibaba Cluster Trace 2018** (`machine_usage.csv`, ~247M raw rows) aggregated into **1-minute bins** over 8 days (`11,206` continuous timesteps) across **96 active machines** (4 near-constant machines `m_51, m_59, m_67, m_87` removed to prevent `StandardScaler` variance explosion).
* Protocol: `seq_len = 96`, `pred_len ∈ {24, 48, 72, 96}`, `enc_in = dec_in = c_out = 96`, 7:1:2 train/val/test split.

---

## Repository Structure

```text
├── MSCNet_baseline/
│   ├── models/
│   │   ├── MSCNet.py                 # Clean Phase 0/3 MSCNet backbone
│   │   ├── DLinear.py                # Phase 4 DLinear baseline
│   │   ├── iTransformer.py           # Phase 4 iTransformer baseline
│   │   ├── PatchTST.py               # Phase 4 PatchTST baseline
│   │   └── MSCNet_{conv,patch,trend}.py
│   ├── layers/                       # RevIN, Transformer, Attention, Embed, Autoformer decomp
│   ├── exp/
│   │   ├── exp_basic.py              # Model registry (MSCNet, DLinear, PatchTST, iTransformer)
│   │   └── exp_main.py               # Training/eval loop + SLAAwareLoss + sla_metrics.npy
│   ├── data_provider/                # Dataset_Custom loader & StandardScaler
│   ├── utils/                        # metrics.py (metric + sla_metric), tools.py
│   └── run.py                        # CLI entry point (--loss [MSE, SLA], --sla_alpha)
├── data_preprocessing/               # Raw trace -> 1-min CSV & variance cleanup
├── notebooks/                        # Colab T4 notebooks (Phases 0–4)
├── docs/                             # Detailed experimental history & frozen future roadmap
├── requirements.txt
└── README.md
```

---

## Setup & Training

```bash
git clone https://github.com/patelkanak23/Workload_Prediction_MTP.git
cd Workload_Prediction_MTP

python -m venv .venv
.venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

Training is executed on **Google Colab (T4 GPU)** using the notebooks in [`notebooks/`](notebooks/README.md). Direct CLI usage from `MSCNet_baseline/`:

```bash
# Phase 3: MSCNet with SLA-Aware Loss (alpha=2.0)
python run.py \
    --task_name long_term_forecast --is_training 1 \
    --root_path ./dataset/ --data_path alibaba.csv \
    --model_id alibaba_96_96 --model MSCNet --data custom --features M \
    --seq_len 96 --label_len 96 --pred_len 96 \
    --enc_in 96 --dec_in 96 --c_out 96 \
    --e_layers 3 --d_layers 1 --n_heads 4 --d_model 128 --d_ff 2048 --factor 3 \
    --loss SLA --sla_alpha 2.0 --des P3_SLA_a2 \
    --batch_size 32 --learning_rate 0.0001 --train_epochs 100 --patience 3 --seed 2022
```

Supported `--model` options: `MSCNet`, `DLinear`, `iTransformer`, `PatchTST`, `MSCNet_conv`, `MSCNet_patch`, `MSCNet_trend`.

---

## Base Papers

1. **MSCNet** — Zhao et al., *"MSCNet: Multi-Scale Network with Convolutions for Long-term Cloud Workload Prediction"*, IEEE TSC 2025. [Paper](https://ieeexplore.ieee.org/abstract/document/10858411) | [Code](https://github.com/ACAT-SCUT/MSCNet)
2. **SMPM** — Seshadri et al., *"Design and Evaluation of a Hierarchical Characterization and Adaptive Prediction Model for Cloud Workloads"*, IEEE TCC 2024.
