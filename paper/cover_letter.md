# Cover Letter

Dear Editor-in-Chief and Editorial Board,

Please find enclosed our manuscript entitled **"Does PC-based causal feature selection pay off? An evaluation against simple baselines"** for consideration as an original research article.

This manuscript presents a controlled, negative-and-nuanced empirical evaluation of PC-based causal feature selection, using the scikit-learn-compatible system `DAG-X` (`cfss`) as the system under test against eight non-trivial feature selection baselines, Invariant Causal Prediction (ICP) on multi-site clinical data, and ground-truth oracles across Bayesian networks, synthetic structural causal models, real-world tabular benchmarks, distribution shifts, and bootstrap stability protocols. Rather than claiming superiority, the paper documents where constraint-based causal selection fails—specifically under latent confounding (where identifiability flags become unreliable), under sample-size and orientation variance (causing lower stability), and under inner cross-validation of the PC significance threshold $\alpha$—and compares causal-ancestor selection against Markov-blanket expansion (`dag_x_mb`) and simpler predictive baselines.

The manuscript is original, has not been published previously, and is not under consideration elsewhere. All code and scripts to reproduce every number, table, and figure in the manuscript are included in the anonymized artifact repository (`[ANONYMOUS_REPO_URL]`).

Thank you for your time and consideration.

Sincerely,

[Corresponding Author Name (Anonymized for Review)]  
[Affiliation]  
[Email]
