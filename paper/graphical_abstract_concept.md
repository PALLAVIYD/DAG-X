# Graphical Abstract Concept (For Author Illustration)

**Title Banner:** *Auditable Causal Feature Selection (`DAG-X`): Where Backdoor Explanations Help and Where PC-Based Selection Fails*

**Layout (3-Panel Left-to-Right Flow):**

1. **Panel 1 — The Auditable 5-Step Pipeline (Left):**
   - Input: Tabular data $(\mathbf{X}, Y)$ inside `fit()` (leakage-safe `sklearn` transformer).
   - Flow: `MI Prefilter` $\to$ `PC DAG Discovery` (`target_is_sink` / `alpha="cv"`) $\to$ `Backdoor Identifiability Check` $\to$ `ATE + Bootstrap CI` $\to$ `Structured Report` (selected features + adjustment sets + non-identifiability reasons).

2. **Panel 2 — Where `DAG-X` Helps vs. Where It Loses (Center):**
   - **Helps (Green check):** Synthetic SCM spurious filtering (`0.78` vs. `2.82` for correlation) & human-readable causal explanations (adjustment sets, reverse-causation flags).
   - **Loses (Red cross):** Real CV AUC (`0.8125` vs. `0.8338` SHAP, `matched_k`), `pgmpy` BN recovery (`0.302` vs. `0.475` IAMB at `24.31 s` vs. `0.12 s`), bootstrap stability (`0.4274` vs. `0.7912` correlation), and out-of-design Bank Marketing (`0.5802` vs. `0.6535` MI).

3. **Panel 3 — Root Cause of Shift Failure (Right):**
   - Small causal diagram showing unobserved confounder $U \to X_{\mathrm{spur}}$ and $U \to Y$: no observed conditioning set blocks $X_{\mathrm{spur}} \leftarrow U \rightarrow Y$, so PC admits `0.9` intervened spurious proxies/run ($R^2 = 0.0431$ vs. `0.4285` IAMB).
   - Takeaway callout: *Reserve PC + backdoor selection for structural auditability under plausible causal sufficiency; use FCI/PAGs or predictive selectors otherwise.*