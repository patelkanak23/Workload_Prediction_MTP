# Frozen Future Roadmap (Phases 5A – 8)

> **Status:** Frozen plan following completion of Phases 0–4. Each phase includes pre-registered success criteria and Colab T4 scoping guardrails.

| Phase | Proposed Work | Compute | Success Criteria |
| :---: | :--- | :--- | :--- |
| **5A** | **Safety-Margin & Quantile-Loss Validation** ($\hat{y}+c$, $\hat{y}+k\sigma_X$, Quantile $\tau \in \{0.6, 0.7, 0.8\}$) | Low (post-hoc + 6 runs at $H \in \{24,96\}$) | `SLAAwareLoss` achieves better SVR/Shortfall vs. OPR Pareto tradeoff at matched over-provisioning budgets (with $c, k$ tuned on `val` and pre-RevIN $\sigma_X$) |
| **5B** | **Cross-Channel Attention** ($2 \times 2$ controlled ablation on `MSCNet`) | Medium (8 runs across $H \in \{24,48,72,96\}$) | Lower forecasting error or provisioning risk at comparable cost (single clean residual block; no multi-variant loop if neutral) |
| **6** | **Adaptive SLA-Aware Penalty** ($\alpha(X) = 1 + (\alpha_{\max}-1)r(X)$) | Medium | Better accuracy–risk–capacity tradeoff than multiple fixed penalties under a common evaluation cost function |
| **7** | **Trace-Driven Autoscaling Simulator** (Python, inverse-transformed CPU%) | CPU-only | Lower simulated capacity shortages and operational cost vs. static, reactive, MSE, safety-margin, and fixed-SLA scaling |
| **8** | **Second Cloud Trace + 3-Seed Validation** (`MSCNet+MSE`, `MSCNet+SLA`, `Final`) | Medium–High | Improvements generalize to Google/Azure trace and remain consistent (`mean ± std`) across 3 seeds |

*Dropped:* FFT frequency-domain branch (redundant with patching over short $L = 96$ min windows).
