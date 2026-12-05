# Colab Training Notebooks

All training and evaluation notebooks are designed for **Google Colab (T4 GPU)**. Upload `dataset/alibaba.csv` when prompted inside each notebook.

| Notebook | Phase | Purpose |
| :--- | :---: | :--- |
| [`01_train_mscnet.ipynb`](01_train_mscnet.ipynb) | **Phase 0** | Reproduce baseline `MSCNet` on `alibaba.csv` (`MSE` loss, $H \in \{24, 48, 72, 96\}$) |
| [`02_train_agmsnet_phase1.ipynb`](02_train_agmsnet_phase1.ipynb) | **Phase 1** | Ablation: `AdaptiveGate` inside `MSPBlock` (cross-scale context injection) |
| [`03_train_agmsnet_phase2.ipynb`](03_train_agmsnet_phase2.ipynb) | **Phase 2** | Ablation: Pre-RevIN `RegimeDetector` + fixed `metrics.npy` `[MAE, MSE, RMSE]` parser |
| [`04_train_agmsnet_phase3.ipynb`](04_train_agmsnet_phase3.ipynb) | **Phase 3** | **`SLAAwareLoss` ($\alpha = 2.0, 3.0$) vs. `MSELoss`**, cloud SLA metrics (`SVR`, `Shortfall`, `MUP`, `OPR`, `SLACost`), and burst plots |
| [`05_benchmark_baselines.ipynb`](05_benchmark_baselines.ipynb) | **Phase 4** | Multi-baseline benchmark (`DLinear`, `iTransformer`, `PatchTST`, `MSCNet`) under both `MSE` and `SLA` loss |
