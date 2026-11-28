# StatGate-ML: Automated Data Quality Gate & Concept Drift Governance Engine

## Overview
**StatGate-ML** is a lightweight, production-ready data governance framework designed to bridge statistical research and ML engineering. It evaluates incoming tabular datasets against reference baselines using non-parametric hypothesis testing, multivariate covariance geometry, and ensemble isolation boundaries to recommend auditable row-level inclusion and exclusion decisions before model training or inference.

## Key Architecture Components
1. **Batch-Level Covariate Shift Detection:** Combines two-sample Kolmogorov-Smirnov (KS) hypothesis tests (alpha = 0.01) with quantile-binned Population Stability Index (PSI > 0.20) to isolate drifted features.
2. **Consensus Row-Level Anomaly Filtering:** Pairs empirical Mahalanobis distance cutoffs with Isolation Forest boundary scoring and schema missingness checks to eliminate corrupted records while minimizing false exclusions on valid tail data.
3. **Auditable Governance Reporting:** Outputs structured diagnostics detailing feature-level drift metrics, exclusion counts, and root-cause breakdowns.


## Benchmark Evaluation Metrics
Evaluated on a 12,000-record multi-feature benchmark subjected to 20% synthetic pipeline corruption (covariate spikes, schema missingness, and label noise):
- **Clean Batch False Exclusion Rate (FER):** ~1.1%
- **Corruption Detection Precision / Recall:** >0.95 Precision / >0.91 Recall
- **Downstream Model Recovery:** Restores gradient-boosted classifier F1-score and ROC-AUC under poisoned ingestion regimes.
- **Throughput:** >45,000 rows/sec on standard CPU hardware.
