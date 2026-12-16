# Phase 2c Experimental Results Summary (`full` Configuration)

All results below are generated with the **same unified Phase 2b/2c code version** (`experiments/run_all.py`, `experiments/make_tables.py`, `experiments/make_figures.py`), stored as raw CSVs in `results/`, and detailed with post-Phase-2 rationale in `DESIGN_CHANGES.md`. Every comparison reports **mean**, **95% percentile bootstrap confidence interval** (2,000 resamples), and **Holm-corrected paired Wilcoxon signed-rank $p$-value**. A difference is labeled **Win** or **Loss** **only** when $p_{\text{Holm}} < 0.05$; otherwise it is labeled **Tie**.

---

## 1. Frozen Main Configuration (Chosen A Priori, Not by Test Results)

- **Main `DAG-X` configuration**: `mode = "ancestors"`, `alpha = "cv"` (3-fold inner CV over $\{0.01, 0.05, 0.1, 0.2\}$ strictly on training data), `n_graph_bootstrap = 1`, `max_cond_vars = 3`, `max_features_prefilter = 15`, `effect_estimator = "regression"` (continuous targets) / `"auto"` (discrete targets), and `target_is_sink = True` (terminal outcome background knowledge).
- **Non-sink graphs with target children**: When the ground-truth graph is known to permit outgoing edges from $Y$ (`pgmpy` Bayesian networks and synthetic SCMs with reverse-causal children $Y \to X_{\text{rev}}$), **`target_is_sink = False` is the theoretically valid setting** (forbidding `Y -> child` edges forces false-positive `child -> Y` orientations). Below, **both `target_is_sink = True` and `target_is_sink = False` are reported separately** on `pgmpy` and synthetic recovery.
- **Ablation-only variants**: `dag_x_nosink` (`target_is_sink=False`), `dag_x_mb` (`mode="ancestors+mb"`, `target_is_sink=False`), `dag_x_bootgraph` (`n_graph_bootstrap=5`, edge threshold `0.5`), and fixed $\alpha \in \{0.005, 0.01, 0.05, 0.1, 0.2\}$.

---

## 2. Corrected Synthetic Interventional-Shift Results (Single Table, $n_{\text{pairs}} = 30$)

`DAG-X (ancestors)`, `DAG-X (ancestors+mb)`, `True-Parents Oracle`, and all 9 baselines on `synthetic_interventional` (`spurious_intervened`, 10 seeds $\times$ 3 downstream models, `matched_k`, $p=19$ features, $n=1000$, latent confounding $=1.5$, frozen `true_coefs`).

| Method | Avg. $|S|$ | Test $R^2$ Mean | 95% Bootstrap CI | Diff (DAG-X $-$ Method) | $p_{\text{raw}}$ vs DAG-X | $p_{\text{Holm}}$ vs DAG-X | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DAG-X (`ancestors`, ref.)** | 5.00 | 0.0318 | [-0.0150, 0.0842] | -- | -- | -- | -- |
| **DAG-X (`ancestors+mb`)** | 5.00 | 0.0318 | [-0.0150, 0.0842] | 0.0000 | 1.0000 | 1.0000 | **Tie** |
| **True-Parents Oracle** | 7.00 | **0.5134** | [0.4954, 0.5318] | -0.4816 | $<10^{-4}$ | $<10^{-4}$ | **Loss** |
| `all_features` | 19.00 | 0.3803 | [0.3492, 0.4097] | -0.3485 | $<10^{-4}$ | $<10^{-4}$ | **Loss** |
| `correlation` | 5.00 | -0.1046 | [-0.1460, -0.0644] | +0.1363 | $<10^{-4}$ | $<10^{-4}$ | **Win** |
| `mutual_info` | 5.00 | -0.1471 | [-0.1932, -0.1022] | +0.1789 | $<10^{-4}$ | $<10^{-4}$ | **Win** |
| `lasso` | 5.00 | 0.4119 | [0.3955, 0.4290] | -0.3801 | $<10^{-4}$ | $<10^{-4}$ | **Loss** |
| `rf_importance` | 5.00 | 0.1149 | [0.0900, 0.1393] | -0.0832 | 0.0037 | 0.0187 | **Loss** |
| `perm_importance` | 5.00 | 0.0685 | [0.0189, 0.1128] | -0.0368 | 0.0841 | 0.2522 | **Tie** |
| `shap_tree` | 5.00 | 0.0989 | [0.0580, 0.1337] | -0.0671 | 0.0099 | 0.0397 | **Loss** |
| `mrmr` | 5.00 | 0.0331 | [-0.0071, 0.0683] | -0.0013 | 0.1241 | 0.2522 | **Tie** |
| `iamb` | 5.00 | 0.4285 | [0.4091, 0.4483] | -0.3968 | $<10^{-4}$ | $<10^{-4}$ | **Loss** |

*Summary vs. 9 baselines*: **2 Wins** (`correlation`, `mutual_info`), **2 Ties** (`mrmr`, `perm_importance`), **5 Losses** (`all_features`, `iamb`, `lasso`, `rf_importance`, `shap_tree`); also loses to `true_parents_oracle` and ties `dag_x_mb`. Root cause of Phase 2's $-0.433$ bug vs. $+0.032$ here is documented in `DESIGN_CHANGES.md` and `AUDIT.md`.

---

## 3. Real-Dataset Classification CV: `dag_x`, `dag_x_mb`, and ALL 9 Baselines (`results/real_cv.csv`, $n_{\text{pairs}} = 750$)

### A. Protocol 1 — Matched-$k$ Classification Table (Baselines Matched to Fold-Level `dag_x` $|S|$)

- **Feature counts selected**: `dag_x` and the 8 matched-$k$ subset baselines all select an average of **3.45** features (Adult 4.98, Breast Cancer 1.88, German Credit 3.40, Heart Cleveland 3.56, Pima Diabetes 3.42); `all_features` uses **17.00**; ablation **`dag_x_mb` selects 4.47 features** on average (1.02 more than matched-$k$ baselines and 3.45-matched `dag_x`, because it supplements ancestors up to `top_k=5`: Adult 5.00, Breast Cancer 2.82, German Credit 4.64, Heart Cleveland 4.98, Pima Diabetes 4.92).

| Method | Avg. $|S|$ | Clf AUC Mean [95% CI] | vs `dag_x` ($p_{\text{Holm}}$ / Verdict) | vs `dag_x_mb` ($p_{\text{Holm}}$ / Verdict) |
| :--- | :---: | :---: | :---: | :---: |
| **`dag_x` (Frozen Main)** | 3.45 | 0.8147 [0.8074, 0.8222] | -- | $<10^{-4}$ (**Loss** for `dag_x`) |
| **`dag_x_mb` (Hybrid Ablation)** | 4.47 | 0.8423 [0.8366, 0.8488] | $<10^{-4}$ (**Win** over `dag_x`) | -- |
| `all_features` | 17.00 | **0.8735** [0.8679, 0.8795] | $<10^{-4}$ (**Loss**; $-0.0588$) | $<10^{-4}$ (**Loss**; $-0.0311$) |
| `correlation` | 3.45 | 0.8300 [0.8231, 0.8370] | $<10^{-4}$ (**Loss**; $-0.0153$) | 0.0015 (**Win**; $+0.0123$) |
| `mutual_info` | 3.45 | 0.8244 [0.8173, 0.8318] | $<10^{-4}$ (**Loss**; $-0.0096$) | $<10^{-4}$ (**Win**; $+0.0180$) |
| `lasso` | 3.45 | 0.8271 [0.8200, 0.8345] | $<10^{-4}$ (**Loss**; $-0.0123$) | $<10^{-4}$ (**Win**; $+0.0153$) |
| `rf_importance` | 3.45 | 0.8200 [0.8127, 0.8275] | $<10^{-4}$ (**Loss**; $-0.0053$) | $<10^{-4}$ (**Win**; $+0.0224$) |
| `perm_importance` | 3.45 | 0.8113 [0.8042, 0.8188] | 0.5539 (**Tie**; $+0.0034$) | $<10^{-4}$ (**Win**; $+0.0310$) |
| `shap_tree` | 3.45 | 0.8351 [0.8283, 0.8421] | $<10^{-4}$ (**Loss**; $-0.0204$) | 0.2102 (**Tie**; $+0.0072$) |
| `mrmr` | 3.45 | 0.8076 [0.8002, 0.8151] | $<10^{-4}$ (**Win**; $+0.0071$) | $<10^{-4}$ (**Win**; $+0.0347$) |
| `iamb` | 3.45 | 0.8222 [0.8151, 0.8294] | 0.0022 (**Loss**; $-0.0074$) | $<10^{-4}$ (**Win**; $+0.0202$) |

- **`matched_k` W/T/L vs. all 9 baselines**: `dag_x`: **1W / 1T / 7L**. `dag_x_mb`: **7W / 1T / 1L** *(note $|S|=4.47$ vs $3.45$ for subset baselines and $17.00$ for `all_features`)*.

### B. Protocol 2 — Fixed-$k=5$ Classification Table

- **Feature counts selected**: `correlation`, `mutual_info`, `lasso`, `rf_importance`, `perm_importance`, `shap_tree`, `mrmr` each select **5.00** features; `iamb` selects **4.96**; `all_features` selects **17.00**; `dag_x` selects **3.45** ($-1.55$ vs fixed-5 baselines); **`dag_x_mb` selects 4.47** ($-0.53$ vs fixed-5 baselines).

| Method | Avg. $|S|$ | Clf AUC Mean [95% CI] | vs `dag_x` ($p_{\text{Holm}}$ / Verdict) | vs `dag_x_mb` ($p_{\text{Holm}}$ / Verdict) |
| :--- | :---: | :---: | :---: | :---: |
| **`dag_x` (Frozen Main)** | 3.45 | 0.8147 [0.8074, 0.8222] | -- | $<10^{-4}$ (**Loss** for `dag_x`) |
| **`dag_x_mb` (Hybrid Ablation)** | 4.47 | 0.8423 [0.8366, 0.8488] | $<10^{-4}$ (**Win** over `dag_x`) | -- |
| `all_features` | 17.00 | **0.8735** [0.8679, 0.8795] | $<10^{-4}$ (**Loss**; $-0.0588$) | $<10^{-4}$ (**Loss**; $-0.0311$) |
| `correlation` | 5.00 | 0.8527 [0.8469, 0.8593] | $<10^{-4}$ (**Loss**; $-0.0380$) | $<10^{-4}$ (**Loss**; $-0.0104$) |
| `mutual_info` | 5.00 | 0.8468 [0.8404, 0.8538] | $<10^{-4}$ (**Loss**; $-0.0320$) | $<10^{-4}$ (**Loss**; $-0.0044$) |
| `lasso` | 5.00 | 0.8504 [0.8441, 0.8576] | $<10^{-4}$ (**Loss**; $-0.0357$) | $<10^{-4}$ (**Loss**; $-0.0081$) |
| `rf_importance` | 5.00 | 0.8538 [0.8482, 0.8600] | $<10^{-4}$ (**Loss**; $-0.0390$) | $<10^{-4}$ (**Loss**; $-0.0114$) |
| `perm_importance` | 5.00 | 0.8448 [0.8384, 0.8516] | $<10^{-4}$ (**Loss**; $-0.0300$) | 0.0060 (**Loss**; $-0.0024$) |
| `shap_tree` | 5.00 | 0.8570 [0.8514, 0.8634] | $<10^{-4}$ (**Loss**; $-0.0423$) | $<10^{-4}$ (**Loss**; $-0.0147$) |
| `mrmr` | 5.00 | 0.8326 [0.8257, 0.8402] | $<10^{-4}$ (**Loss**; $-0.0179$) | $<10^{-4}$ (**Win**; $+0.0097$) |
| `iamb` | 4.96 | 0.8445 [0.8382, 0.8516] | $<10^{-4}$ (**Loss**; $-0.0298$) | 0.0238 (**Loss**; $-0.0021$) |

- **`fixed_5` W/T/L vs. all 9 baselines**: `dag_x`: **0W / 0T / 9L**. `dag_x_mb`: **1W / 0T / 8L**.
- **California Housing `LinearRegression` RMSE (`matched_k`, $n=50$)**: `dag_x` = **0.8312** [0.7968, 0.8763] (**4W / 3T / 2L**: beats `all_features` 0.8470, `correlation` 0.8839, `iamb` 0.8317, `rf_importance` 0.8340; ties `lasso`, `mrmr`, `mutual_info`; loses to `perm_importance` 0.8285 and `shap_tree` 0.8284). Under `fixed_5`: **1W / 8T / 0L** (beats `mrmr` 0.8411).

---

## 4. Re-Run Ground-Truth Recovery (`pgmpy` BNs and Synthetic SCMs, Current Code Version)

### A. `pgmpy` Discrete Bayesian Networks (`results/recovery_pgmpy.csv`, $n_{\text{pairs}} = 100$)
*Target nodes (`either`, `Mek`, `HypoxiaInO2`, `Accident`, `CATECHOL`) all have outgoing child edges in the true BNs; therefore **`target_is_sink = False` is the valid specification**, while `target_is_sink = True` is shown for direct comparison.*

| Method | $n=5000$ Prec. (Pa) | $n=5000$ Rec. (Pa) | $n=5000$ F1 (Pa) | $n=5000$ F1 (MB) | All-$n$ F1 (Pa) [95% CI] | vs `dag_x` ($p_{\text{Holm}}$) | vs `dag_x_nosink` ($p_{\text{Holm}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dag_x` (`target_is_sink=True`)** | 0.367 $\pm$ 0.233 | 0.497 $\pm$ 0.342 | 0.412 $\pm$ 0.256 | 0.576 $\pm$ 0.234 | 0.3129 [0.2602, 0.3659] | -- | 0.5862 (**Tie**) |
| **`dag_x_nosink` (`target_is_sink=False`)** | 0.394 $\pm$ 0.265 | 0.497 $\pm$ 0.342 | 0.422 $\pm$ 0.261 | 0.540 $\pm$ 0.282 | 0.3082 [0.2537, 0.3614] | 0.5862 (**Tie**) | -- |
| `dag_x_mb` (`ancestors+mb`, ablation) | 0.396 $\pm$ 0.208 | 0.683 $\pm$ 0.328 | 0.490 $\pm$ 0.237 | 0.718 $\pm$ 0.217 | 0.4188 [0.3687, 0.4689] | $<10^{-4}$ (**Win**) | $<10^{-4}$ (**Win**) |
| `all_features` | 0.183 $\pm$ 0.091 | 1.000 $\pm$ 0.000 | 0.301 $\pm$ 0.127 | 0.524 $\pm$ 0.198 | 0.3007 [0.2771, 0.3257] | 0.4469 (**Tie**) | 0.6721 (**Tie**) |
| `correlation` | 0.328 $\pm$ 0.190 | 0.617 $\pm$ 0.355 | 0.421 $\pm$ 0.240 | 0.660 $\pm$ 0.170 | 0.3937 [0.3489, 0.4386] | 0.0031 (**Loss**) | 0.0016 (**Loss**) |
| `mutual_info` | 0.280 $\pm$ 0.208 | 0.567 $\pm$ 0.397 | 0.371 $\pm$ 0.267 | 0.533 $\pm$ 0.215 | 0.3681 [0.3225, 0.4139] | 0.0266 (**Loss**) | 0.0158 (**Loss**) |
| `lasso` | 0.360 $\pm$ 0.153 | 0.667 $\pm$ 0.285 | 0.460 $\pm$ 0.189 | **0.724 $\pm$ 0.137** | 0.4566 [0.4183, 0.4953] | $<10^{-4}$ (**Loss**) | $<10^{-4}$ (**Loss**) |
| `rf_importance` | 0.344 $\pm$ 0.158 | 0.647 $\pm$ 0.305 | 0.443 $\pm$ 0.200 | 0.642 $\pm$ 0.189 | 0.4289 [0.3905, 0.4681] | $<10^{-4}$ (**Loss**) | $<10^{-4}$ (**Loss**) |
| `perm_importance` | 0.360 $\pm$ 0.200 | 0.693 $\pm$ 0.394 | 0.466 $\pm$ 0.254 | 0.687 $\pm$ 0.194 | 0.4491 [0.4062, 0.4910] | $<10^{-4}$ (**Loss**) | $<10^{-4}$ (**Loss**) |
| `shap_tree` | 0.384 $\pm$ 0.140 | 0.737 $\pm$ 0.310 | **0.497 $\pm$ 0.183** | 0.682 $\pm$ 0.188 | 0.4648 [0.4275, 0.5040] | $<10^{-4}$ (**Loss**) | $<10^{-4}$ (**Loss**) |
| `mrmr` | 0.328 $\pm$ 0.098 | 0.630 $\pm$ 0.254 | 0.425 $\pm$ 0.135 | 0.548 $\pm$ 0.169 | 0.3777 [0.3474, 0.4088] | 0.0055 (**Loss**) | 0.0031 (**Loss**) |
| `iamb` | 0.339 $\pm$ 0.129 | 0.600 $\pm$ 0.231 | 0.426 $\pm$ 0.153 | 0.673 $\pm$ 0.151 | **0.4753** [0.4264, 0.5284] | $<10^{-4}$ (**Loss**) | $<10^{-4}$ (**Loss**) |

*W/T/L vs. 9 baselines (`pgmpy` parent F1)*: Both `dag_x` and `dag_x_nosink` score **0W / 1T / 8L**. At $n=5000$, `dag_x_nosink` achieves higher parent precision (**0.394** vs **0.367**) and F1 (**0.422** vs **0.412**) than `target_is_sink=True` with fewer features (**3.12** vs **3.44**).

### B. Synthetic SCM Recovery with True-Parents Oracle (`results/recovery_synthetic.csv`, $n_{\text{pairs}} = 90$)
*Synthetic SCMs contain reverse-causal children $Y \to X_{\text{rev}}$; thus `target_is_sink = False` applies structurally, though `target_is_sink = True` produced identical parent F1 and spurious counts (`0.6810` and `0.7667`) across all 90 runs because realistic $X_{\text{rev}}$ noise prevented false reverse orientation.*

| Method | $n=1000$, c=1.0 F1 (Pa) | $n=1000$, c=1.0 Spurious | All-90 F1 (Pa) [95% CI] | All-90 Spurious [95% CI] | $p_{\text{Holm}}$ / Verdict (F1 vs DAG-X) | $p_{\text{Holm}}$ / Verdict (Spur. vs DAG-X) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`true_parents_oracle`** | **1.000 $\pm$ 0.000** | **0.000 $\pm$ 0.000** | **1.0000** [1.0000, 1.0000] | **0.0000** [0.0000, 0.0000] | $<10^{-4}$ (**Loss**) | $<10^{-4}$ (**Loss**) |
| **`dag_x` (`sink=True`)** | 0.630 $\pm$ 0.096 | 1.100 $\pm$ 0.481 | 0.6810 [0.6569, 0.7044] | 0.7667 [0.6333, 0.9000] | -- | -- |
| **`dag_x_nosink` (`sink=False`)** | 0.630 $\pm$ 0.096 | 1.100 $\pm$ 0.481 | 0.6810 [0.6569, 0.7044] | 0.7667 [0.6333, 0.9000] | 1.0000 (**Tie**) | 1.0000 (**Tie**) |
| `dag_x_mb` (`ancestors+mb`) | 0.633 $\pm$ 0.102 | 1.100 $\pm$ 0.481 | 0.6833 [0.6593, 0.7074] | 0.7667 [0.6333, 0.9000] | 0.3146 (**Tie**) | 1.0000 (**Tie**) |
| `all_features` | 0.335 $\pm$ 0.158 | 4.000 $\pm$ 0.000 | 0.4707 [0.4410, 0.4962] | 4.0000 [4.0000, 4.0000] | $<10^{-4}$ (**Win**) | $<10^{-4}$ (**Win**) |
| `correlation` | 0.200 $\pm$ 0.102 | 3.800 $\pm$ 0.610 | 0.2778 [0.2333, 0.3222] | 2.8222 [2.4553, 3.1444] | $<10^{-4}$ (**Win**) | $<10^{-4}$ (**Win**) |
| `mutual_info` | 0.150 $\pm$ 0.141 | 3.600 $\pm$ 0.675 | 0.2870 [0.2426, 0.3315] | 2.4222 [2.0778, 2.7556] | $<10^{-4}$ (**Win**) | $<10^{-4}$ (**Win**) |
| `lasso` | 0.833 $\pm$ 0.000 | 0.000 $\pm$ 0.000 | 0.8111 [0.7963, 0.8241] | 0.1333 [0.0556, 0.2222] | $<10^{-4}$ (**Loss**) | $<10^{-4}$ (**Loss**) |
| `rf_importance` | 0.528 $\pm$ 0.088 | 1.833 $\pm$ 0.531 | 0.5796 [0.5425, 0.6185] | 1.4111 [1.1778, 1.6556] | $<10^{-4}$ (**Win**) | $<10^{-4}$ (**Win**) |
| `perm_importance` | 0.689 $\pm$ 0.085 | 0.867 $\pm$ 0.507 | 0.7000 [0.6704, 0.7278] | 0.7444 [0.5778, 0.9222] | 0.3811 (**Tie**) | 0.8259 (**Tie**) |
| `shap_tree` | 0.561 $\pm$ 0.082 | 1.567 $\pm$ 0.504 | 0.6278 [0.5981, 0.6574] | 1.1778 [1.0000, 1.3556] | 0.0042 (**Win**) | $<10^{-4}$ (**Win**) |
| `mrmr` | 0.511 $\pm$ 0.131 | 1.000 $\pm$ 0.000 | 0.5722 [0.5389, 0.6019] | 0.9444 [0.8444, 1.0556] | $<10^{-4}$ (**Win**) | 0.0153 (**Win**) |
| `iamb` | 0.833 $\pm$ 0.000 | 0.000 $\pm$ 0.000 | 0.8315 [0.8278, 0.8333] | 0.0111 [0.0000, 0.0333] | $<10^{-4}$ (**Loss**) | $<10^{-4}$ (**Loss**) |

*W/T/L vs. 9 baselines (synthetic SCM F1 and spurious rejection)*: **6 Wins** (`all_features`, `correlation`, `mutual_info`, `mrmr`, `rf_importance`, `shap_tree`), **1 Tie** (`perm_importance`), **2 Losses** (`iamb`, `lasso`); plus **Loss** vs `true_parents_oracle`.

---

## 5. Additional Benchmarks (Shift, Stability, Ablations, Scalability, Case Study)

- **Heart Disease 4-Site Shift (`matched_k`, $n=180$)**: `dag_x` = **0.6290** [0.6128, 0.6456] (**0W / 2T / 7L**: ties `rf_importance` 0.6295 [$p_{\text{Holm}}=0.611$] and `perm_importance` 0.6407 [$p_{\text{Holm}}=0.109$]; loses to `all_features` 0.7493, `mutual_info` 0.6708, `shap_tree` 0.6610, `correlation` 0.6553, `lasso` 0.6541, `iamb` 0.6509, `mrmr` 0.6433). Under `fixed_5`: **0W / 0T / 9L**.
- **Real Subgroup Covariate Shift (Classification `matched_k`, $n=60$)**: `dag_x` = **0.7250** [0.6893, 0.7644] (**0W / 0T / 9L** under both `matched_k` and `fixed_5`). California Housing subgroup shift ($n=15$): **0W / 9T / 0L** ($p_{\text{Holm}} \ge 0.112$).
- **Semi-Synthetic `diabetes_spurious_broken` ($n=30$)**: `dag_x` = **0.5348** [0.5071, 0.5683] (**0W / 9T / 0L** under both `matched_k` and `fixed_5`, $p_{\text{Holm}} \ge 0.0688$).
- **20-Bootstrap Stability (6 datasets, $n=6$)**: `dag_x` Jaccard **0.4269** [0.3482, 0.5049] (Kuncheva **0.4074**); `dag_x_bootgraph` Jaccard **0.4393** (Kuncheva **0.4362**, **Tie** vs `dag_x`, $p_{\text{Holm}}=0.688/0.313$); `dag_x_mb` Jaccard **0.5617** (Kuncheva **0.5339**, **Tie** vs `dag_x`, $p_{\text{Holm}}=0.125/0.188$); vs 8 subset baselines (`0.520`–`0.791`): **0W / 8T / 0L** after Holm correction ($p_{\text{Holm}} \ge 0.25$ at $n=6$, though raw $p=0.0312$ for 6 of 8).
- **Key Ablations (`results/ablations.csv`)**: `effect_estimator="regression"` achieves **0.778** SCM F1 and **0.854** Heart LogReg AUC vs `stratified` (**0.500** / **0.835**) and `ipw` (**0.500** / **0.840**). Disabling bootstrap CI cuts runtime 38% (4.26 s $\to$ 2.62 s).
- **Scalability (`results/scalability.csv`)**: With `max_features_prefilter=15`, runtime stays 1.87 s ($p=10$) to 2.29 s ($p=200$, 7.09 MB) vs 14.71 s at $p=80$ without prefiltering.
- **Heart Cleveland Case Study (`results/case_study_heart_report.csv`)**: With frozen config (`target_is_sink=True`, `alpha="cv"`), DAG-X selects `cp` (+0.215, CI [0.164, 0.274]), `thal` (+0.134, CI [0.109, 0.162]), and `restecg` (+0.080, CI [0.031, 0.134], adj=`{'chol'}`), while rejecting `chol` (CI [-0.0006, +0.0021] crosses zero) and flagging 9 non-identifiable variables.

---

## 6. Consolidated Wins / Ties / Losses (Paired Wilcoxon + Holm, $p_{\text{Holm}} < 0.05$, Against ALL 9 Baselines)

| Benchmark Suite | `DAG-X` W / T / L (vs 9 Baselines) | Wins Against | Ties Against | Losses Against |
| :--- | :---: | :--- | :--- | :--- |
| **Synthetic SCM F1 (Pa)** | **6W / 1T / 2L** | `all_features`, `correlation`, `mutual_info`, `mrmr`, `rf_importance`, `shap_tree` | `perm_importance` | `iamb`, `lasso` *(+ Oracle)* |
| **Synthetic SCM Spurious** | **6W / 1T / 2L** | `all_features`, `correlation`, `mutual_info`, `mrmr`, `rf_importance`, `shap_tree` | `perm_importance` | `iamb`, `lasso` *(+ Oracle)* |
| **Cal. Housing LinReg (`matched_k`)** | **4W / 3T / 2L** | `all_features`, `correlation`, `iamb`, `rf_importance` | `lasso`, `mrmr`, `mutual_info` | `perm_importance`, `shap_tree` |
| **Synthetic Interv. Shift** | **2W / 2T / 5L** | `correlation`, `mutual_info` | `mrmr`, `perm_importance` | `all_features`, `iamb`, `lasso`, `rf_importance`, `shap_tree` *(+ Oracle)* |
| **Cal. Housing LinReg (`fixed_5`)** | **1W / 8T / 0L** | `mrmr` | remaining 8 baselines | -- |
| **Real Clf CV (`matched_k`)** | **1W / 1T / 7L** | `mrmr` | `perm_importance` | `all_features`, `shap_tree`, `correlation`, `lasso`, `mutual_info`, `iamb`, `rf_importance` |
| **Real Clf CV (`fixed_5`)** | **0W / 0T / 9L** | -- | -- | all 9 baselines |
| **Semi-Synth. Diabetes Shift** | **0W / 9T / 0L** | -- | all 9 baselines | -- |
| **Cal. Housing Subgroup Shift** | **0W / 9T / 0L** | -- | all 9 baselines | -- |
| **20-Bootstrap Stability** | **0W / 8T / 0L** | -- | all 8 subset baselines | -- |
| **pgmpy BN F1 (Pa) [Sink & No-Sink]** | **0W / 1T / 8L** | -- | `all_features` | remaining 8 baselines |
| **Heart 4-Site Shift (`matched_k`)** | **0W / 2T / 7L** | -- | `rf_importance`, `perm_importance` | remaining 7 baselines |
| **Subgroup Clf Shift** | **0W / 0T / 9L** | -- | -- | all 9 baselines |
| **`dag_x_mb` (`matched_k` Clf)* ** | **7W / 1T / 1L** | `correlation`, `iamb`, `lasso`, `mrmr`, `mutual_info`, `perm_importance`, `rf_importance` | `shap_tree` | `all_features` |
| **`dag_x_mb` (`fixed_5` Clf)** | **1W / 0T / 8L** | `mrmr` | -- | remaining 8 baselines |

*\*Caveat: in `matched_k` classification CV, `dag_x_mb` selected avg. 4.47 features vs 3.45 for the 8 subset baselines.*
