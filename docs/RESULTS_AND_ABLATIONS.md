# Experimental Results & Ablation Record (Phases 0 – 4)

> **Dataset:** Alibaba Cluster Trace 2018 (`alibaba.csv`, 96 machines, 11,206 timesteps at 1-min resolution, $L = 96$, 7:1:2 split, `StandardScaler`).  
> **Protocol:** `batch_size=32`, `Adam(lr=1e-4)` with `type1` halving schedule, `train_epochs=100`, `patience=3`, `seed=2022`.

---

## 1. Phase 0: MSCNet Baseline Reproduction

| $H$ | Paper MSE | Our MSE | Paper MAE | Our MAE | Our RMSE |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **24** | `0.5687` | **`0.4630`** | `0.4565` | `0.4927` | `0.6804` |
| **48** | `0.6274` | **`0.5638`** | `0.4986` | `0.5438` | `0.7509` |
| **72** | `0.6622` | **`0.6447`** | `0.5215` | `0.5794` | `0.8029` |
| **96** | `0.6893` | `0.7213` | `0.5379` | `0.6144` | `0.8493` |

---

## 2. Phase 1: Adaptive Scale Gating (Neutral Ablation)

Replaced static `nn.Linear(seq_len, seq_len)` in `MSPBlock` with dynamic `AdaptiveGate` across 4 iterations (`v1` GAP+Softmax, `v2` `[mean, std, max]`+Softmax, `v3` raw input+Sigmoid, `v4` cross-scale context residual).

| $H$ | Phase 0 MSE / MAE | Phase 1 v1 | Phase 1 v2 | Phase 1 v3 | Phase 1 v4 (Final) | $\Delta$ (v4 vs P0) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **24** | `0.4630` / `0.4927` | `0.4640` / `0.4931` | `0.4651` / `0.4942` | `0.4631` / `0.4932` | `0.4625` / `0.4929` | `-0.1%` / `+0.0%` |
| **48** | `0.5638` / `0.5438` | `0.5644` / `0.5424` | `0.5642` / `0.5428` | `0.5695` / `0.5501` | `0.5687` / `0.5485` | `+0.9%` / `+0.9%` |
| **72** | `0.6447` / `0.5794` | `0.6481` / `0.5868` | `0.6460` / `0.5809` | `0.6451` / `0.5804` | `0.6447` / `0.5801` | `-0.0%` / `+0.1%` |
| **96** | `0.7213` / `0.6144` | `0.7238` / `0.6143` | `0.7273` / `0.6184` | `0.7278` / `0.6161` | `0.7246` / `0.6146` | `+0.5%` / `+0.0%` |

**Root Causes:** (1) Linear absorption ($\text{Linear}(w\cdot x) = w\cdot\text{Linear}(x)$), (2) `codeEncoder` self-attention already performs dynamic cross-scale weighting, and (3) RevIN removes per-window variance before `MSPBlock`.

---

## 3. Phase 2: Pre-RevIN Regime Injection (Neutral Ablation + Metrics Bug Fix)

Injected pre-RevIN statistical descriptors via `RegimeDetector` before `MSPBlock` (`v1` 5-feat additive, `v2` scaled additive `regime_scale`, `v3` 3 scale-invariant shape features, `v4` bounded multiplicative `tanh` gate).

During analysis, we caught and fixed an index-ordering bug in the evaluation notebooks (`exp_main.py` saves `metrics.npy` as `[MAE, MSE, RMSE, MAPE, MSPE, ms]`, verified via $\sqrt{\text{MSE}} = \text{RMSE}$). Once corrected, all Phase 2 variants were neutral ($\pm 1\text{--}2\%$):

| Variant | $H=24$ MSE / MAE | $H=48$ MSE / MAE | $H=72$ MSE / MAE | $H=96$ MSE / MAE |
| :--- | :---: | :---: | :---: | :---: |
| **Phase 0 Baseline** | `0.4630` / `0.4927` | `0.5638` / `0.5438` | `0.6447` / `0.5794` | `0.7213` / `0.6144` |
| **Phase 2 v1** (5 feat, add) | `0.4640` / `0.4959` | `0.5624` / `0.5435` | `0.6381` / `0.5787` | `0.7065` / `0.6102` |
| **Phase 2 v4** (3 feat, mult) | `0.4629` / `0.4931` | `0.5641` / `0.5422` | `0.6456` / `0.5802` | `0.7255` / `0.6167` |

**Takeaway:** Under channel-independent RevIN (`normalize -> predict -> denormalize`), within-channel symmetric-MSE representation capacity is already saturated.

---

## 4. Phase 3: SLA-Aware Asymmetric Loss & Cloud Provisioning Metrics

Shifted from architecture tweaks to domain-aligned optimization on the clean `MSCNet` backbone:

$$\mathcal{L}_{\text{SLA}}(\hat{Y}, Y) = \frac{1}{N} \sum_{i=1}^{N} \left[ 1 + (\alpha - 1)\,\mathbb{I}(\hat{y}_i - y_i < 0) \right](\hat{y}_i - y_i)^2$$

### 4.1. `MSCNet` with `MSELoss` (Phase 0) vs. `SLAAwareLoss` ($\alpha = 2.0$)

| $H$ | P0 MSE | P3 MSE | $\Delta$ MSE | P0 MAE | P3 MAE | P0 SVR (%) | P3 SVR (%) | $\Delta$ SVR | P0 Shortfall | P3 Shortfall | $\Delta$ Shortfall | P0 MUP | P3 MUP | P0 OPR | P3 OPR | P0 SLACost | P3 SLACost |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **24** | `0.4630` | `0.4884` | `+5.5%` | `0.4927` | `0.5251` | `46.22%` | **`35.36%`** | **`-10.86 pp`** | `0.2546` | **`0.1869`** | **`-26.6%`** | `0.5508` | **`0.5287`** | `0.2382` | `0.3382` | `0.7515` | **`0.6978`** |
| **48** | `0.5638` | `0.6001` | `+6.4%` | `0.5438` | `0.5834` | `45.44%` | **`34.46%`** | **`-10.98 pp`** | `0.2747` | **`0.1984`** | **`-27.8%`** | `0.6045` | **`0.5758`** | `0.2691` | `0.3849` | `0.9096` | **`0.8481`** |
| **72** | `0.6447` | `0.6738` | `+4.5%` | `0.5794` | `0.6156` | `46.72%` | **`35.49%`** | **`-11.22 pp`** | `0.3014` | **`0.2197`** | **`-27.1%`** | `0.6451` | **`0.6191`** | `0.2780` | `0.3959` | `1.0544` | **`0.9701`** |
| **96** | `0.7213` | `0.7633` | `+5.8%` | `0.6144` | `0.6571` | `45.48%` | **`34.27%`** | **`-11.20 pp`** | `0.3101` | **`0.2234`** | **`-28.0%`** | `0.6820` | **`0.6519`** | `0.3042` | `0.4337` | `1.1710` | **`1.0870`** |

### 4.2. Penalty Sensitivity Study ($\alpha \in \{1.0, 2.0, 3.0\}$)

| $H$ | Setting | Target Expectile $\tau = \frac{\alpha}{\alpha+1}$ | MSE | MAE | SVR (%) | Shortfall | MUP | OPR |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **24** | $\alpha = 1.0$ (MSE) | `0.500` | `0.4630` | `0.4927` | `46.22%` | `0.2546` | `0.5508` | `0.2382` |
| **24** | $\alpha = 2.0$ (SLA) | `0.667` | `0.4884` | `0.5251` | `35.36%` | `0.1869` | `0.5287` | `0.3382` |
| **24** | $\alpha = 3.0$ (SLA) | `0.750` | `0.5371` | `0.5633` | **`29.66%`** | **`0.1535`** | `0.5175` | `0.4098` |
| **96** | $\alpha = 1.0$ (MSE) | `0.500` | `0.7213` | `0.6144` | `45.48%` | `0.3101` | `0.6820` | `0.3042` |
| **96** | $\alpha = 2.0$ (SLA) | `0.667` | `0.7633` | `0.6571` | `34.27%` | `0.2234` | `0.6519` | `0.4337` |
| **96** | $\alpha = 3.0$ (SLA) | `0.750` | `0.8345` | `0.7011` | **`28.90%`** | **`0.1827`** | `0.6324` | `0.5184` |

---

## 5. Phase 4: Multi-Baseline Benchmarking (`DLinear`, `iTransformer`, `MSCNet`)

| Model | $H$ | MSE (`MSE`) | MSE (`SLA`) | $\Delta$ MSE | SVR (`MSE`) | SVR (`SLA`) | $\Delta$ SVR | Short (`MSE`) | Short (`SLA`) | $\Delta$ Short | SLACost (`MSE`) | SLACost (`SLA`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DLinear`** | 24 | `0.4737` | `0.4816` | `+1.7%` | `45.89%` | `39.82%` | `-6.07 pp` | `0.2637` | `0.2245` | `-14.9%` | `0.7740` | `0.7380` |
| **`DLinear`** | 48 | `0.5639` | `0.5675` | `+0.6%` | `46.65%` | `40.69%` | `-5.96 pp` | `0.2927` | `0.2513` | `-14.2%` | `0.9329` | `0.8840` |
| **`DLinear`** | 72 | `0.6370` | `0.6397` | `+0.4%` | `46.40%` | `40.87%` | `-5.53 pp` | `0.3116` | `0.2702` | `-13.3%` | `1.0618` | `1.0077` |
| **`DLinear`** | 96 | `0.7068` | `0.7067` | `-0.0%` | `46.49%` | `41.40%` | `-5.08 pp` | `0.3311` | `0.2912` | `-12.1%` | `1.1907` | `1.1324` |
| **`iTransformer`** | 24 | `0.4802` | `0.5031` | `+4.8%` | `46.97%` | `36.34%` | `-10.63 pp` | `0.2639` | `0.1950` | `-26.1%` | `0.7814` | `0.7222` |
| **`iTransformer`** | 48 | `0.5741` | `0.5948` | `+3.6%` | `47.48%` | `37.33%` | `-10.15 pp` | `0.2915` | `0.2188` | `-24.9%` | `0.9410` | `0.8661` |
| **`iTransformer`** | 72 | `0.6511` | `0.7076` | `+8.7%` | `43.11%` | `32.64%` | `-10.48 pp` | `0.2789` | `0.2005` | `-28.1%` | `1.0305` | `0.9796` |
| **`iTransformer`** | 96 | `0.7287` | `0.7819` | `+7.3%` | `43.40%` | `33.42%` | `-9.98 pp` | `0.2966` | `0.2173` | `-26.7%` | `1.1591` | `1.0987` |
| **`MSCNet`** | 24 | **`0.4630`** | `0.4884` | `+5.5%` | `46.22%` | **`35.36%`** | **`-10.86 pp`** | **`0.2546`** | **`0.1869`** | **`-26.6%`** | `0.7515` | **`0.6978`** |
| **`MSCNet`** | 48 | **`0.5638`** | `0.6001` | `+6.4%` | `45.44%` | **`34.46%`** | **`-10.98 pp`** | **`0.2747`** | **`0.1984`** | **`-27.8%`** | `0.9096` | **`0.8481`** |
| **`MSCNet`** | 72 | `0.6447` | `0.6738` | `+4.5%` | `46.72%` | `35.49%` | **`-11.23 pp`** | `0.3014` | `0.2197` | `-27.1%` | `1.0544` | **`0.9701`** |
| **`MSCNet`** | 96 | `0.7213` | `0.7633` | `+5.8%` | `45.48%` | `34.27%` | **`-11.21 pp`** | `0.3101` | `0.2234` | **`-28.0%`** | `1.1710` | **`1.0870`** |

**Findings:**
1. `SLAAwareLoss` improves `SVR`, `Shortfall`, and `SLACost` in **12/12 runs** across all three architectural families.
2. Expressive nonlinear RevIN + attention models (`iTransformer`, `MSCNet`) achieve ~2× larger shortfall reduction than linear `DLinear` (`-26.5%` and `-27.4%` vs. `-13.5%`).
3. `MSCNet + SLAAwareLoss` achieves the lowest average SVR (`34.90%`), lowest average shortfall (`0.2071`, 20.1% lower than `DLinear + SLA`), and lowest `SLACost` across every horizon.
