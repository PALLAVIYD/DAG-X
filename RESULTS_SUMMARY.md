# DAG-X (`cfss`) Experimental Results Summary (Phase 2d)

All numbers below are computed directly from CSV outputs in `results/` (`recovery_pgmpy.csv`, `recovery_synthetic.csv`, `real_cv.csv`, `distribution_shift.csv`, `synth_shift_diagnosis.csv`, `heart_icp_loso.csv`, `stability.csv`, `ablations.csv`, `scalability.csv`, `case_study_heart_report.csv`).

---

## 1. Canonical Configuration & Provenance

The canonical `DAG-X` configuration (`dag_x`) was **frozen before Phase 2c runs, after design changes following Phase 2** (full provenance in [DESIGN_CHANGES.md](file:///C:/Projects/DAG-X-main%20(1)/DAG-X-main/DESIGN_CHANGES.md)):
- **`mode = "ancestors"`** (hybrid predictive variant `dag_x_mb` uses `mode = "ancestors+mb"`, `target_is_sink = False`)
- **`target_is_sink = True`** via `ExpertKnowledge` (with `target_is_sink = False` reported separately as `dag_x_nosink` on ground-truth graph benchmarks where $Y$ has observed children)
- **`alpha = "cv"`** (3-fold inner CV over $\{0.01, 0.05, 0.1, 0.2\}$ inside `fit()` only)
- **`n_graph_bootstrap = 1`** (`n_graph_bootstrap = 5` evaluated as stability ablation `dag_x_bootgraph`)
- **`effect_estimator`**: `"regression"` (continuous) / `"auto"` stratified (discrete), `max_features_prefilter = 15`

---

## 2. Where DAG-X Wins, Ties, and Loses (8 Non-Trivial Baselines; Independent Units)

Per Phase 2d statistical rules, **`all_features` is excluded** from all Wins/Ties/Losses counts and Friedman tests (shown only as a full-set reference comparator). Pairwise Wilcoxon + Holm tests ($\alpha = 0.05$) are applied to **independent-unit suites with $n > 6$**; for suites with $n \le 6$ units, exact counts are reported instead of Win/Tie/Loss significance labels. Correlated CV fold-level tests ($n=750$) are separated as supplementary only.

### Summary vs. the 8 Non-Trivial Baselines (`correlation`, `mutual_info`, `lasso`, `rf_importance`, `perm_importance`, `shap_tree`, `mrmr`, `iamb`)

| Benchmark Suite | Indep. Unit ($n$) | `dag_x` W / T / L (or Counts) | Key Specific Results vs. Non-Trivial Baselines |
| :--- | :--- | :--- | :--- |
| **Synthetic Recovery ($F_1$ parents)** | 18 configs | **4 / 2 / 2** | **Wins**: `correlation`, `mutual_info`, `mrmr`, `rf_importance` ($p_{\text{Holm}} \le 0.038$); **Ties**: `perm_importance`, `shap_tree`; **Losses**: `iamb` (`0.8315` vs `0.6810`, $p_{\text{Holm}}=0.0017$), `lasso` (`0.8111`, $p_{\text{Holm}}=0.0021$). |
| **Synthetic Recovery (spurious sel.)** | 18 configs | **3 / 3 / 2** | Selects fewer spurious features (`0.77`) than `correlation` (`2.82`), `mutual_info` (`2.42`), `rf_importance` (`1.41`), $p_{\text{Holm}} \le 0.033$; more than `iamb` (`0.01`, $p_{\text{Holm}}=0.0051$) and `lasso` (`0.13`, $p_{\text{Holm}}=0.0074$). |
| **Synthetic Interventional Shift ($R^2$)** | 10 seeds | **0 / 6 / 2** | **Losses**: `iamb` (`0.4285`) and `lasso` (`0.4119`) vs `dag_x` (`0.0431` diag / `0.0318` prefilter, $p_{\text{Holm}} \le 0.0176$). Numerically above `correlation` (`-0.1046`) and `mutual_info` (`-0.1471`), which are **Ties** after Holm correction at $n=10$ ($p_{\text{Holm}} = 0.186 / 0.082$ diag; $0.0684$ prefilter). |
| **Real Clf CV (`matched_k`, AUC)** | 5 datasets / 15 blocks | Friedman $\chi^2=19.04$ ($p=0.0147$) / $\chi^2=41.48$ ($p=1.7\times 10^{-6}$) | **Counts ($n=5$ datasets)**: better than `perm_importance` & `mrmr` on 3/5; `lasso`, `rf_importance`, `iamb` on 1/5; worse on **5/5** vs `shap_tree`, `correlation`, `mutual_info`. *(In contrast, `dag_x_mb` is better on 4/5 vs 5 baselines, 3/5 vs `correlation`, 2/5 vs `shap_tree`—though using `4.47` vs `3.45` features.)* |
| **Real Clf CV (`fixed_5`, AUC)** | 5 datasets / 15 blocks | Friedman $\chi^2=26.13$ ($p=0.0010$) / $\chi^2=55.89$ ($p=3.0\times 10^{-9}$) | **Counts ($n=5$ datasets)**: worse on **5/5** vs `correlation`, `mutual_info`, `lasso`, `rf_importance`, `perm_importance`, `shap_tree`, `mrmr`, and **4/5** vs `iamb`. `dag_x_mb` better on 3/5 vs `perm_importance`/`mrmr`, worse on **5/5** vs `shap_tree`/`correlation`. |
| **Cal Housing LinReg (`matched_k`, RMSE)** | 10 seeds | **0 / 8 / 0** | Nominally lowest error against `lasso` (`0.8312` vs `0.8873`, $p_{\text{raw}}=0.0098$, $p_{\text{Holm}}=0.0781$) and `correlation` (`0.8839`, $p_{\text{raw}}=0.0273$, $p_{\text{Holm}}=0.1914$), all 8 **Ties** under Holm. *(Under `fixed_5` LinReg: **1 / 7 / 0**, beating `correlation` $p_{\text{Holm}}=0.0312$.)* |
| **Cal Housing 3-Model Mean (RMSE)** | 10 seeds | **0 / 4 / 4** (`matched_k`) / **0 / 1 / 7** (`fixed_5`) | Tree-based selectors outperform `dag_x` (`0.7567`) on RF/GB (`matched_k` losses to `rf`, `perm`, `shap`, `iamb`, $p_{\text{Holm}} \le 0.0488$; `fixed_5` loses to all except `correlation`). |
| **Heart 4-Site Shift (`matched_k`, AUC)** | 12 site pairs | **0 / 7 / 1** | **Loss**: `mutual_info` (`0.6708` vs `0.6290`, $p_{\text{Holm}}=0.0312$); 7 Ties. *(Under `fixed_5`: **0 / 0 / 8**, loses to all 8 baselines, $p_{\text{Holm}} \le 0.0210$.)* Note: `dag_x_mb` achieves `0.7331` (**2/6/0** at `matched_k` with `3.90` features vs `2.13`; **0/8/0** at `fixed_5`). |
| **Semi-Synthetic Diabetes Shift (AUC)** | 10 seeds | **0 / 8 / 0** | `dag_x` achieves highest point mean (`0.5348` vs `0.5006–0.5201`), but all 8 pairwise comparisons are **Ties** ($p_{\text{Holm}} \ge 0.625$). |
| **`pgmpy` BN Recovery ($F_1$ parents)** | 5 BNs | Counts only ($n=5$) | Better on **2/5** vs `mutual_info` and `mrmr`; **1/5** vs `correlation`, `lasso`, `rf`, `perm`, `shap`; **0/5** vs `iamb`. `dag_x_mb`: better **4/5** vs `mutual_info`/`mrmr`, **3/5** vs `correlation`, **1/5–2/5** vs others. |
| **Subgroup Clf Shift (`matched_k`, AUC)** | 4 datasets | Counts only ($n=4$) | Better on **2/4** vs `perm_importance`; **1/4** vs `correlation`, `mutual_info`, `lasso`, `rf`, `mrmr`, `iamb`; **0/4** vs `shap_tree`. |
| **Stability (20 Bootstraps, Jaccard)** | 6 datasets | Counts only ($n=6$) | Lower stability than `correlation`, `mutual_info`, `shap_tree`, `rf_importance`, `iamb`, `lasso` on **6/6** datasets (`0.4269` vs `0.5891–0.7912`); better on **1/6** vs `perm_importance`, **2/6** vs `mrmr`. |

---

## 3. Ground-Truth Feature Recovery (`pgmpy` BNs & Synthetic SCMs)

When target $Y$ has observed children (all `pgmpy` BNs except `asia` and all synthetic SCMs), **`target_is_sink = False` (`dag_x_nosink`) is the structurally valid specification**; `target_is_sink = True` (`dag_x`) is shown alongside to isolate the effect of the sink constraint.

### 3A. `pgmpy` Bayesian Networks (5 BNs $\times$ 4 Sample Sizes $\times$ 5 Seeds = 100 Runs/Method)

| Method | Mean $F_1$ (Parents) | Mean Precision (Parents) | Mean Recall (Parents) | Mean $F_1$ (MB) | Mean `n_sel` | Mean Runtime (s) | Counts Better than `dag_x`? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `iamb` | 0.4753 | 0.4277 | 0.5750 | 0.6302 | 4.21 | 0.12 | `dag_x` better on 0/5 BNs |
| `shap_tree` | 0.4648 | 0.3600 | 0.6842 | 0.6564 | 5.00 | 1.26 | `dag_x` better on 1/5 BNs |
| `lasso` | 0.4566 | 0.3560 | 0.6650 | 0.6931 | 5.00 | 0.03 | `dag_x` better on 1/5 BNs |
| `perm_importance` | 0.4491 | 0.3480 | 0.6617 | 0.6367 | 5.00 | 2.48 | `dag_x` better on 1/5 BNs |
| `rf_importance` | 0.4289 | 0.3320 | 0.6308 | 0.6262 | 5.00 | 0.42 | `dag_x` better on 1/5 BNs |
| **`dag_x_mb`** *(Sink=False, Anc+MB)* | **0.4188** | **0.3702** | **0.5583** | **0.5764** | **3.94** | **5.57** | Better than `dag_x` (`0.3129`) |
| `correlation` | 0.3937 | 0.3040 | 0.5833 | 0.6284 | 5.00 | 0.01 | `dag_x` better on 1/5 BNs |
| `mrmr` | 0.3777 | 0.2900 | 0.5642 | 0.4944 | 5.00 | 0.26 | `dag_x` better on 2/5 BNs |
| `mutual_info` | 0.3681 | 0.2800 | 0.5542 | 0.5264 | 5.00 | 0.26 | `dag_x` better on 2/5 BNs |
| **`dag_x`** *(Sink=True, canonical)* | **0.3129** | **0.3125** | **0.3667** | **0.4085** | **2.75** | **24.96** | Reference |
| **`dag_x_nosink`** *(Sink=False, valid for non-sink Y)* | **0.3082** | **0.3083** | **0.3617** | **0.3969** | **2.67** | **24.05** | Similar to `dag_x` |
| *`all_features` (Reference)* | *0.3007* | *0.1835* | *1.0000* | *0.5242* | *19.60* | *0.00* | *Full-set ref.* |

### 3B. Synthetic SCMs (`recovery_synthetic.csv`, 18 Configs $\times$ 5 Seeds = 90 Runs/Method)

| Method | Mean $F_1$ (Parents) | Mean Prec. (Parents) | Mean Recall (Parents) | Mean $F_1$ (MB) | Spurious Sel. | Mean `n_sel` | $p_{\text{Holm}}$ ($F_1$ vs `dag_x`, $n=18$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *`true_parents_oracle` (Upper Bound)* | *1.0000* | *1.0000* | *1.0000* | *0.8235* | *0.0000* | *7.00* | *Upper-bound oracle* |
| `iamb` | 0.8315 | 0.9978 | 0.7127 | 0.6652 | 0.0111 | 5.00 | `0.0017` (**Loss** for `dag_x`) |
| `lasso` | 0.8111 | 0.9733 | 0.6952 | 0.6489 | 0.1333 | 5.00 | `0.0021` (**Loss** for `dag_x`) |
| `perm_importance` | 0.7000 | 0.8400 | 0.6000 | 0.5674 | 0.7444 | 5.00 | `0.4211` (**Tie**) |
| **`dag_x_mb`** *(Ancestors+MB)* | **0.6833** | **0.8200** | **0.5857** | **0.5644** | **0.7667** | **5.00** | *Comparator* |
| **`dag_x`** *(Sink=True, canonical)* | **0.6810** | **0.8200** | **0.5825** | **0.5623** | **0.7667** | **4.98** | Reference |
| **`dag_x_nosink`** *(Sink=False, valid for non-sink Y)* | **0.6810** | **0.8200** | **0.5825** | **0.5623** | **0.7667** | **4.98** | Identical to `dag_x` |
| `shap_tree` | 0.6278 | 0.7533 | 0.5381 | 0.5096 | 1.1778 | 5.00 | `0.1216` (**Tie**) |
| `rf_importance` | 0.5796 | 0.6956 | 0.4968 | 0.4785 | 1.4111 | 5.00 | `0.0383` (**Win** for `dag_x`) |
| `mrmr` | 0.5722 | 0.6867 | 0.4905 | 0.4859 | 0.9444 | 5.00 | `0.0058` (**Win** for `dag_x`) |
| `mutual_info` | 0.2870 | 0.3444 | 0.2460 | 0.3422 | 2.4222 | 5.00 | `0.0015` (**Win** for `dag_x`) |
| `correlation` | 0.2778 | 0.3333 | 0.2381 | 0.2904 | 2.8222 | 5.00 | `0.0016` (**Win** for `dag_x`) |
| *`all_features` (Reference)* | *0.4707* | *0.3163* | *1.0000* | *0.6067* | *4.0000* | *27.89* | *Full-set ref.* |

---

## 4. Downstream Performance on Real Datasets (`results/real_cv.csv`)

Five classification datasets (5-fold CV $\times$ 10 seeds $\times$ 3 models = 750 evaluations/method) plus California Housing regression. For classification, 95% bootstrap CIs are computed across the **50 dataset-seed means** (`5 datasets x 10 seeds`).

### 4A. Classification — `matched_k` vs. `fixed_5` Protocols (with `dag_x_mb` Included)

**Important caveat on `matched_k` vs `dag_x_mb`:** In `matched_k`, each baseline selects the number of features selected by canonical **`dag_x`** in that fold (mean **`3.45`** features across datasets), whereas `dag_x_mb` selects **`4.47`** features (up to `top_k=5` using Markov-blanket neighbors). Thus `fixed_5` (where baselines select **`5.00`**, except `iamb` at `4.96`) is the fairer subset-size comparison for `dag_x_mb`, while `matched_k` matches subset size specifically to `dag_x`.

| Method | `matched_k` 5-DS Mean AUC [95% CI (50 DS-Seeds)] | `matched_k` Avg `n_sel` | `matched_k` Friedman Rank ($n=15$ blocks, $k=10$ / $k=9^*$) | `matched_k` `dag_x` Better on DS (/5) | `fixed_5` 5-DS Mean AUC [95% CI (50 DS-Seeds)] | `fixed_5` Avg `n_sel` | `fixed_5` Friedman Rank ($n=15$ blocks, $k=10$ / $k=9^*$) | `fixed_5` `dag_x` Better on DS (/5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`all_features` (Ref.)* | *0.8735 [0.8531, 0.8943]* | *17.00* | *--* | *0/5* | *0.8735 [0.8531, 0.8943]* | *17.00* | *--* | *0/5* |
| **`dag_x_mb`** *(Anc+MB, Sink=F)* | **0.8423 [0.8217, 0.8622]** | **4.47** | **3.07** / **2.93**$^*$ | *1/5 (`dag_x` < `mb` 4/5)* | **0.8423 [0.8217, 0.8622]** | **4.47** | **6.53** / **6.40**$^*$ | *1/5* |
| `shap_tree` | 0.8351 [0.8160, 0.8547] | 3.45 | 2.87 / 2.87$^*$ | 0/5 (`dag_x` worse 5/5) | 0.8570 [0.8364, 0.8792] | 5.00 | 2.53 / 2.53$^*$ | 0/5 (`dag_x` worse 5/5) |
| `rf_importance` | 0.8200 [0.7975, 0.8414] | 3.45 | 5.60 / 5.47$^*$ | 1/5 | 0.8538 [0.8319, 0.8736] | 5.00 | 4.20 / 4.13$^*$ | 0/5 (`dag_x` worse 5/5) |
| `correlation` | 0.8300 [0.8111, 0.8487] | 3.45 | 3.93 / 3.87$^*$ | 0/5 (`dag_x` worse 5/5) | 0.8527 [0.8320, 0.8749] | 5.00 | 3.60 / 3.53$^*$ | 0/5 (`dag_x` worse 5/5) |
| `lasso` | 0.8271 [0.8048, 0.8483] | 3.45 | 5.07 / 4.87$^*$ | 1/5 | 0.8504 [0.8264, 0.8742] | 5.00 | 3.87 / 3.87$^*$ | 0/5 (`dag_x` worse 5/5) |
| `mutual_info` | 0.8244 [0.8036, 0.8456] | 3.45 | 5.40 / 5.33$^*$ | 0/5 (`dag_x` worse 5/5) | 0.8468 [0.8226, 0.8705] | 5.00 | 5.47 / 5.40$^*$ | 0/5 (`dag_x` worse 5/5) |
| `perm_importance` | 0.8113 [0.7917, 0.8308] | 3.45 | 7.27 / 6.73$^*$ | 3/5 | 0.8448 [0.8209, 0.8679] | 5.00 | 6.47 / 6.47$^*$ | 0/5 (`dag_x` worse 5/5) |
| `iamb` | 0.8222 [0.8015, 0.8428] | 3.45 | 6.13 / 5.73$^*$ | 1/5 | 0.8445 [0.8204, 0.8684] | 4.96 | 5.27 / 5.13$^*$ | 1/5 |
| `mrmr` | 0.8076 [0.7851, 0.8304] | 3.45 | 7.73 / 7.20$^*$ | 3/5 | 0.8326 [0.8077, 0.8577] | 5.00 | 7.80 / 7.53$^*$ | 0/5 (`dag_x` worse 5/5) |
| **`dag_x`** *(Sink=True, canonical)* | **0.8147 [0.7924, 0.8359]** | **3.45** | **7.93** / **7.07**$^\dagger$ | Ref. | **0.8147 [0.7924, 0.8359]** | **3.45** | **9.27** / **8.40**$^\dagger$ | Ref. |
| *`dag_x_nosink` (Ablation)* | *0.7898 [0.7652, 0.8143]* | *3.10* | *--* | *0/5* | *0.7898 [0.7652, 0.8143]* | *3.10* | *--* | *0/5* |

Notes on independent-unit Friedman + Nemenyi tests ($k=9$ non-trivial methods excluding `all_features`):
- With **`dag_x`** + 8 baselines ($k=9$, CD $= 5.373$ at $n=5$, CD $= 3.102$ at $n=15$):
  - `matched_k`: $n=5$ datasets $\chi^2 = 19.040, p = 0.0147$; $n=15$ dataset$\times$model blocks $\chi^2 = 41.476, p = 1.70 \times 10^{-6}$ (`shap_tree` avg rank `2.33`, `correlation` `3.27`, ..., `mrmr` `6.87`, `dag_x` `7.07`$^\dagger$; difference vs `shap_tree` and `correlation` exceeds CD $= 3.102$).
  - `fixed_5`: $n=5$ datasets $\chi^2 = 26.133, p = 9.97 \times 10^{-4}$; $n=15$ blocks $\chi^2 = 55.893, p = 2.96 \times 10^{-9}$ (`dag_x` avg rank `8.40`$^\dagger$; significantly behind `shap_tree`, `lasso`, `correlation`, `rf_importance`, `iamb`, `mutual_info`).
- With **`dag_x_mb`** + 8 baselines ($k=9^*$):
  - `matched_k` ($n=15$ blocks): $\chi^2 = 37.671, p = 8.66 \times 10^{-6}$; `dag_x_mb` ranks 2nd (`2.93`, just behind `shap_tree` `2.87`) using `4.47` features vs `3.45`.
  - `fixed_5` ($n=15$ blocks): $\chi^2 = 41.956, p = 1.38 \times 10^{-6}$; `dag_x_mb` ranks 7th (`6.40`), behind `shap_tree` (`2.53`, gap `3.87 > CD = 3.102`, significant), while within CD of `correlation` (`3.53`), `lasso` (`3.87`), and `rf_importance` (`4.13`).
- **Supplementary Correlated Fold-Level W/T/L ($n=750$ pairs, non-independent):** vs the 8 non-trivial baselines, `dag_x` scores **1 W / 1 T / 6 L** (`matched_k`; beats `mrmr`, ties `perm_importance`, loses to 6) and **0 W / 0 T / 8 L** (`fixed_5`); `dag_x_mb` scores **7 W / 1 T / 0 L** (`matched_k`; ties `shap_tree`, beats 7) and **1 W / 0 T / 7 L** (`fixed_5`; beats `mrmr`, loses to 7).

#### Per-Dataset Mean AUC (`matched_k` / `fixed_5`)
- `adult`: `dag_x` `0.8446`, `dag_x_mb` `0.8419`, `shap_tree` `0.8645` / `0.8646`, `lasso` `0.8671` / `0.8673`, `all_features` `0.8905`.
- `breast_cancer`: `dag_x` `0.9158`, `dag_x_mb` `0.9682`, `shap_tree` `0.9211` / `0.9824`, `lasso` `0.9155` / `0.9881`, `all_features` `0.9921`.
- `german_credit`: `dag_x` `0.6916`, `dag_x_mb` `0.7273`, `shap_tree` `0.7283` / `0.7403`, `lasso` `0.7029` / `0.7181`, `all_features` `0.7682`.
- `heart_cleveland`: `dag_x` `0.8184`, `dag_x_mb` `0.8510`, `shap_tree` `0.8525` / `0.8719`, `lasso` `0.8425` / `0.8620`, `all_features` `0.8914`.
- `pima_diabetes`: `dag_x` `0.8032`, `dag_x_mb` `0.8233`, `shap_tree` `0.8092` / `0.8259`, `lasso` `0.8073` / `0.8167`, `all_features` `0.8252`.

### 4B. Regression (`california_housing`, $n=10$ Seeds)
- **LinearRegression RMSE (`n=10` seeds)**: `dag_x` (`0.8312`, `3.76` features) nominally outperforms `lasso` (`0.8873`), `mrmr` (`0.8857`), and `correlation` (`0.8839`) under `matched_k` (**0 W / 8 T / 0 L** after Holm correction; lowest raw $p$ is `lasso` $p_{\text{raw}}=0.0098, p_{\text{Holm}}=0.0781$) and beats `correlation` (`0.9241`, $p_{\text{Holm}}=0.0312$) under `fixed_5` (**1 W / 7 T / 0 L**). `dag_x_mb` (`4.96` features) gets `0.8609`.
- **3-Model Mean RMSE (`linreg+rf+gb`, $n=10$ seeds)**: `dag_x` (`0.7567`) scores **0 W / 4 T / 4 L** under `matched_k` (losing to `rf`, `perm`, `shap`, `iamb` at $0.7137\text{--}0.7198$, $p_{\text{Holm}} \le 0.0488$) and **0 W / 1 T / 7 L** under `fixed_5` (tying `correlation`, losing to 7 at $0.6718\text{--}0.7259$). `dag_x_mb` (`0.7220`) closes most of the RF/GB gap (`0.6587` RF / `0.6465` GB vs `0.7424` / `0.6965`).

---

## 5. Synthetic Interventional Shift Diagnosis & `ancestors+mb` Verification

In `results/distribution_shift.csv` (using `max_features_prefilter=15`), `dag_x`, `dag_x_mb`, and `dag_x_nosink` all yielded $R^2 = 0.0318$ (`[-0.0424, 0.1230]`, `5.00` features) vs `true_parents_oracle` `0.5134` (`[0.4931, 0.5332]`, `7.00` features), `iamb` `0.4285`, `lasso` `0.4119`, `all_features` `0.3803`.

To diagnose this gap, we logged feature roles (`true_parent`, `spurious_intervened` $X_{\text{spur}}$, `reverse_causal_child` $X_{\text{rev}}$, `other` noise) across all 10 seeds $\times$ 3 models in `results/synth_shift_diagnosis.csv` (running selectors without `prefilter=15` to inspect raw behavior, plus `oracle_at_5`), with paired Wilcoxon + Holm across $n=10$ independent seeds:

| Method | Shifted $R^2$ [95% CI ($n=10$)] | Avg `n_sel` | `true_parent` | `spurious_intervened` | `reverse_causal_child` | `other` | $p_{\text{Holm}}$ vs `dag_x` (Verdict) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *`true_parents_oracle` (7 parents)* | *0.5134 [0.4927, 0.5329]* | *7.0* | *7.0* | *0.0* | *0.0* | *0.0* | *0.0078 (Ref. Upper Bound)* |
| `iamb` | **0.4285** [0.4008, 0.4555] | 5.0 | 5.0 | **0.0** | 0.0 | 0.0 | `0.0156` (**Loss** for `dag_x`) |
| `lasso` | **0.4119** [0.3888, 0.4337] | 5.0 | 5.0 | **0.0** | 0.0 | 0.0 | `0.0156` (**Loss** for `dag_x`) |
| *`oracle_at_5` (Best 5 true parents)* | *0.4014 [0.3764, 0.4264]* | *5.0* | *5.0* | *0.0* | *0.0* | *0.0* | *0.0078 (Ref. k=5 Upper Bound)* |
| *`all_features` (Ref.)* | *0.3803 [0.3527, 0.4092]* | *19.0* | *7.0* | *4.0* | *3.0* | *5.0* | *0.0078 (Ref.)* |
| `rf_importance` | 0.1149 [0.0740, 0.1557] | 5.0 | 2.1 | 2.9 | 0.0 | 0.0 | `0.5234` (**Tie**) |
| `shap_tree` | 0.0989 [0.0270, 0.1540] | 5.0 | 2.7 | 2.3 | 0.0 | 0.0 | `0.5801` (**Tie**) |
| `perm_importance` | 0.0685 [-0.0118, 0.1417] | 5.0 | 3.3 | 1.7 | 0.0 | 0.0 | `0.9844` (**Tie**) |
| **`dag_x`** *(Sink=True, no prefilter)* | **0.0431 [-0.0374, 0.1264]** | **4.9** | **3.9** | **0.9** | **0.1** | **0.0** | **Reference** *(prefilter=15: `0.0318`)* |
| **`dag_x_nosink`** *(Sink=False)* | 0.0431 [-0.0374, 0.1264] | 4.9 | 3.9 | 0.9 | 0.1 | 0.0 | Identical to `dag_x` |
| **`dag_x_mb`** *(Ancestors+MB)* | 0.0415 [-0.0394, 0.1261] | 5.0 | 3.9 | 0.9 | 0.2 | 0.0 | `1.0000` (**Tie**) |
| `mrmr` | 0.0331 [-0.0288, 0.0933] | 5.0 | 3.4 | 1.4 | 0.0 | 0.2 | `0.9844` (**Tie**) |
| `correlation` | -0.1046 [-0.1676, -0.0403] | 5.0 | 0.6 | 4.0 | 0.4 | 0.0 | `0.1855` (**Tie**, $p_{\text{raw}}=0.0371$) |
| `mutual_info` | -0.1471 [-0.2171, -0.0681] | 5.0 | 0.3 | 4.0 | 0.7 | 0.0 | `0.0820` (**Tie**, $p_{\text{raw}}=0.0137$) |

**Root cause of `DAG-X`'s $R^2 = 0.032\text{--}0.043$:**
1. **`DAG-X` selects intervened spurious features on 8/10 seeds (`0.9` on average):** In `generate_interventional_shift_pair`, latent confounder $U \sim \mathcal{N}(0, 1)$ feeds both $Y$ ($+1.5\, U$) and four collinear proxies $X_{\text{spur},i} = 1.8\, U + \mathcal{N}(0, 0.3^2)$. Because $U$ is unobserved (**causal sufficiency is violated**), observed parents cannot block the latent $X_{\text{spur}} \leftarrow U \rightarrow Y$ path; PC retains an edge from one `X_spur` proxy to $Y$ (`1` spurious feature in 7 seeds, `2` in Seed 7, `0` in Seeds 3 & 5), orients it into $Y$, and the regression estimator assigns it a large positive effect. When test-time $do(X_{\text{spur}})$ replaces `X_spur` with independent noise, the trained downstream weights on `X_spur` inject pure prediction noise, dropping $R^2$ from `0.4014` (`oracle_at_5`) to `0.0431` (`0.0318` with `prefilter=15`). Meanwhile, `iamb` and `lasso` select `5.0` true parents and `0.0` `X_spur` features on all 10 seeds (`0.4285` and `0.4119`).
2. **`mode="ancestors+mb"` is properly wired, but capped by `top_k=5`:** In `cfss/selector.py:295-305`, Markov-blanket expansion only runs when `remaining_slots = max(0, top_k - len(selected_list)) > 0`. In `distribution_shift.csv`, `len(ancestors) == 5` on all 10 seeds, leaving 0 slots. In `synth_shift_diagnosis.csv`, 9/10 seeds still hit `5` ancestors; only on Seed 7 (`dag_x` selected 4 features, $R^2=-0.0713$) did `dag_x_mb` add slot 5 (`1` `reverse_causal_child`, $R^2=-0.1047$, shifting the 10-seed mean to `0.0415`). By contrast, on real classification CV where `dag_x` averages `3.45` features, `dag_x_mb` expands to `4.47`.

---

## 6. Real & Semi-Synthetic Distribution Shift + Heart Disease ICP Baseline

- **Heart Disease 4-Site Shift (`heart_site_shift`, 12 directed pairs)**:
  - Under `matched_k` (`dag_x` avg `2.13` features): `dag_x` `0.6290` `[0.5741, 0.6826]` scores **0 W / 7 T / 1 L** vs the 8 non-trivial baselines (losing to `mutual_info` `0.6708`, $p_{\text{Holm}}=0.0312$; other baselines `0.6295–0.6610`). `dag_x_mb` (`3.90` features) reaches `0.7331` `[0.6915, 0.7712]` (**2 W / 6 T / 0 L** against `2.13`-feature baselines).
  - Under `fixed_5`: `dag_x` (`0.6290`) scores **0 W / 0 T / 8 L** against the 8 baselines (`0.6879–0.7478`, $p_{\text{Holm}} \le 0.0210$), while `dag_x_mb` (`0.7331`) ties all 8 (**0 W / 8 T / 0 L**, `all_features` `0.7493`).
- **Invariant Causal Prediction (`ICP`) Baseline on Heart Sites (`results/heart_icp_loso.csv`)**:
  - Sanity check on a multi-environment synthetic SCM passes (`selected=['X1', 'X2']`, exact true parents, `max_p = 1.0`).
  - Pooled across all 4 Heart sites (`9` variance-screened features, $\alpha = 0.05$ and $0.01$): ICP selects **`[]`** (`0/512` subsets accepted, `max_p = 8.17e-6`).
  - **Leave-One-Site-Out (LOSO)** training on 3 sites and testing on the held-out 4th:
    - `cleveland` test: ICP `[]` (`0` accepted, `max_p=5.74e-6`) mean AUC `0.500` vs `dag_x` `0.793`, `iamb` `0.841`, `lasso` `0.841`, `shap_tree` `0.831`.
    - `hungarian` test: ICP `[]` (`0` accepted, `max_p=1.13e-5`) mean AUC `0.500` vs `dag_x` `0.794`, `iamb` `0.742`, `lasso` `0.799`, `shap_tree` `0.799`.
    - `switzerland` test: ICP `['age']` (`41` accepted, `max_p=0.9977`) mean AUC `0.550` vs `dag_x` `0.565`, `iamb` `0.701`, `lasso` `0.617`, `shap_tree` `0.709`.
    - `va` test: ICP `[]` (`0` accepted, `max_p=2.32e-4`) mean AUC `0.500` vs `dag_x` `0.707`, `iamb` `0.692`, `lasso` `0.687`, `shap_tree` `0.697`.
    - **Overall LOSO mean AUC**: `icp` **`0.513`** (`0.25` features) vs `dag_x` **`0.715`** (`4.75` features), `lasso` `0.736`, `iamb` `0.744`, `shap_tree` `0.759`. Cross-hospital heterogeneity (missingness/encoding/base-rate shift across 3 training environments) violates strict linear residual invariance across all subsets, causing ICP to abstain on 3/4 splits.
- **Semi-Synthetic Spurious-Injection Diabetes Shift (`n=10` seeds)**: `dag_x` gets `0.5348` (`2.9` features) vs `0.5006–0.5091` (`matched_k`) and `0.5040–0.5201` (`fixed_5`), `dag_x_mb` `0.5099` (`3.9` features); all pairwise comparisons vs 8 baselines are **Ties** ($p_{\text{Holm}} \ge 0.625$).
- **Covariate Subgroup Shift**: On $n=4$ classification datasets, `dag_x` (`0.7250`) is better than `perm_importance` (`0.7718`) on 2/4 datasets, 1/4 vs 6 baselines, 0/4 vs `shap_tree` (`0.7912`; `all_features` `0.8063`); `dag_x_mb` reaches `0.7659` (`4.65` features). On California Housing subgroup regression, `dag_x` gets RMSE `1.7181` vs `dag_x_mb` `1.5668`, `shap_tree` `1.3825` (`matched_k`), `all_features` `1.3558`.

---

## 7. Stability, Ablations & Scalability

- **Bootstrap Selection Stability (20 resamples $\times$ 6 real datasets, `results/stability.csv`)**:
  `correlation` `0.7912` (Kuncheva `0.7938`, `5.00` sel), `mutual_info` `0.7821` (`0.7841`, `5.00`), `shap_tree` `0.7726` (`0.7620`, `5.00`), `rf_importance` `0.7603` (`0.7337`, `5.00`), `perm_importance` `0.5964` (`0.5391`, `5.00`), `lasso` `0.5919` (`0.5160`, `5.00`), `iamb` `0.5891` (`0.5362`, `4.98`), `dag_x_mb` `0.5617` (`0.5339`, `4.59`), `mrmr` `0.5196` (`0.4240`, `5.00`), `dag_x_bootgraph` `0.4393` (`0.4362`, `3.31`), `dag_x` `0.4269` (`0.4074`, `3.58`). Exact $n=6$ dataset counts: `dag_x_bootgraph` beats `dag_x` on 3/6 datasets (worse 3/6); `dag_x_mb` beats `dag_x` on 5/6 datasets (worse 1/6).
- **Ablations (`results/ablations.csv`)**:
  - `alpha`: $0.005 / 0.01$ reach synthetic $F_1=0.8333$ (`Heart AUC = 0.8631 / 0.8608`, `3.46–4.49 s`), `0.05` gets $0.7778$ (`0.8539`, `4.28 s`), `cv` gets $0.6667$ (`0.8575`, `32.68 s`).
  - `effect_estimator`: `regression` (`F1=0.7778`, `Heart AUC=0.8539`, `4.26 s`) vs `ipw` (`0.5000`, `0.8400`) and `stratified` (`0.5000`, `0.8354`).
  - `top_k`: `2 -> 4 -> 6 -> 8` raises synthetic $F_1$ from `0.4444 -> 0.6667 -> 0.8718 -> 0.8444` (Heart AUC `0.7685 -> 0.8481 -> 0.8558 -> 0.8552`).
- **Scalability (`results/scalability.csv`)**: Prefilter (`max_features_prefilter=15`) caps runtime at **`1.82–2.29 s`** up to $p = 200$ features (`7.09 MB`), vs `14.55 s` at $p = 80$ without prefilter. Across $n = 200 \dots 10{,}000$ samples ($p=19$), runtime scales `3.45 s -> 40.92 s` (`0.94 MB -> 45.74 MB`).

---

## 8. Cleveland Heart Disease Case Study (Report Format Illustration Only)

`results/case_study_heart_report.csv` illustrates `CausalFeatureSelector.get_report()` on Cleveland Heart Disease (`n=303`, `p=13`):
- **Selected (`selected=True`, `identifiable=True`, `regression`, `p=0.0`)**:
  - `cp`: effect `+0.215`, 95% CI `[+0.164, +0.274]`, adjustment set `∅`
  - `thal`: effect `+0.134`, 95% CI `[+0.109, +0.162]`, adjustment set `∅`
  - `restecg`: effect `+0.080`, 95% CI `[+0.031, +0.134]`, adjustment set `{'chol'}`
- **Rejected (`identifiable=True`, not significant)**: `chol` (effect `+0.0008`, 95% CI `[-0.0006, +0.0021]`, $p=0.23$).
- **Not identifiable / no path found (`identifiable=False`)**: `age`, `sex`, `trestbps`, `fbs`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`.

> **Methodological Caveat:** This case study is presented **solely as an illustration of `DAG-X`'s structured explanation output**, not as causal discovery of heart disease etiology. Clinically, chest pain type (`cp`), thalassemia stress-test defect (`thal`), and resting ECG (`restecg`) are **diagnostic findings or symptoms correlated with underlying coronary pathology rather than established upstream causes**, and their `X -> Y` orientation reflects the `target_is_sink=True` constraint imposed on observational cross-sectional data rather than proof of biological causation.
