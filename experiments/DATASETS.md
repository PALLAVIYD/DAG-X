# Benchmark Datasets: Sources, Licenses, and Details

All datasets used in Phase 2 are loaded programmatically via `pgmpy`, `scikit-learn`, OpenML, or official UCI Machine Learning Repository URLs and cached locally under `experiments/data_cache/` (which is excluded from git).

## 1. Ground-Truth Bayesian Networks (`pgmpy` / bnlearn repository)

| Name | Nodes | Edges | Target Node | Source & License |
| :--- | :---: | :---: | :--- | :--- |
| **Asia** | 8 | 8 | `either` | Lauritzen & Spiegelhalter (1988); via `pgmpy` (`bnlearn/asia`, GPL-3 / bnlearn repository). |
| **Sachs** | 11 | 17 | `Mek` | Sachs et al. (2005); via `pgmpy` (`bnlearn/sachs`, academic / bnlearn repository). |
| **Child** | 20 | 25 | `HypoxiaInO2` | Spiegelhalter et al. (1993); via `pgmpy` (`bnlearn/child`, academic / bnlearn repository). |
| **Insurance** | 27 | 52 | `Accident` | Binder et al. (1997); via `pgmpy` (`bnlearn/insurance`, academic / bnlearn repository). |
| **Alarm** | 37 | 46 | `CATECHOL` | Beinlich et al. (1989); via `pgmpy` (`bnlearn/alarm`, academic / bnlearn repository). |

## 2. Synthetic Structural Causal Models (SCMs)

Generated in-memory with fixed seeds (`experiments/datasets.py:generate_synthetic_scm`):
- Random DAGs (`n_nodes` $\in \{20, 40, 80\}$ and $10\text{--}200$ for scalability) with linear-Gaussian and nonlinear (`tanh`/quadratic) mechanisms.
- Explicit latent confounders ($U \to X_{\text{spurious}}, U \to Y$ with $U$ unobserved), observed confounders ($Z \to X_{\text{true}}, Z \to Y$), reverse-causal descendants ($Y \to X_{\text{rev}}$), and pure noise nodes.

## 3. Real-World Datasets

| Dataset | Samples | Features | Task | Source | License |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Heart Disease (4 Sites)** | 303 (Cleveland), 294 (Hungary), 123 (Switzerland), 200 (VA) | 13 | Binary classification (`num > 0`) | UCI Machine Learning Repository (`heart-disease`, ID 45; Detrano et al., 1989) | CC BY 4.0 (UCI ML Repo) |
| **German Credit** | 1,000 | 20 | Binary classification (`good` vs `bad`) | OpenML `credit-g` (v1, ID 31; UCI Statlog German Credit, Hofmann) | CC BY 4.0 / Public (UCI/OpenML) |
| **Adult** | 48,842 (stratified subsample of 2,500 in CV) | 14 | Binary classification (`>50K`) | OpenML `adult` (v2, ID 1590; UCI Census Income, Kohavi & Becker, 1996) | CC BY 4.0 (UCI/OpenML) |
| **Breast Cancer Wisconsin** | 569 | 30 | Binary classification (`malignant`/`benign`) | `sklearn.datasets.load_breast_cancer` (UCI WDBC, Wolberg et al., 1995) | CC BY 4.0 (UCI) |
| **Pima Indians Diabetes** | 768 | 8 | Binary classification (`tested_positive`) | OpenML `diabetes` (v1, ID 37; NIDDK / Smith et al., 1988) | Public / OpenML |
| **California Housing** | 20,640 (subsample of 2,500 in CV) | 8 | Regression (`MedHouseVal`) | `sklearn.datasets.fetch_california_housing` (Pace & Barry, 1997; StatLib) | Public domain (StatLib / sklearn) |
