# Data Preprocessing

Scripts to convert raw cloud workload traces into the CSV format expected by `Dataset_Custom` in `MSCNet_baseline/data_provider/data_loader.py`.

## Scripts

1. **[`alibaba_preprocess.py`](alibaba_preprocess.py)** — 2-pass chunked processor (`5M` rows/chunk) for the 247M-row Alibaba Cluster Trace 2018 (`machine_usage.csv`):
   * Samples `N_MACHINES = 100` machines (`seed = 2022`).
   * Aggregates irregular ~10-second raw samples into **1-minute bins** (`floor(time_stamp / 60)`), yielding `11,206` continuous timesteps over 8 days (`--freq t`).
   * Fills missing intervals via forward-fill then backward-fill.
2. **[`fix_low_variance.py`](fix_low_variance.py)** — Prevents `StandardScaler` variance explosion during evaluation:
   * Drops machines whose 70% training split standard deviation is `< 1.0` (`4` near-constant machines removed: `m_51, m_59, m_67, m_87`).
   * Renames the remaining **96 active machines** to `m_0 ... m_94, OT`.

## Final Output Format (`dataset/alibaba.csv`)

* **Shape:** `(11206, 97)` (`date` column + `96` machine features)
* **Training Flags:** `--enc_in 96 --dec_in 96 --c_out 96 --freq t`

```csv
date,m_0,m_1,...,m_94,OT
2018-01-01 00:00:00,45.2000,32.1000,...,67.8000,51.4000
2018-01-01 00:01:00,47.8000,33.5000,...,65.2000,50.9000
```
