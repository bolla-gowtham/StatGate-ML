"""
Benchmark Suite for StatGate-ML:
Evaluates OOD Detection AUROC, False Exclusion Rate (FER) on clean data,
Downstream Classifier F1/AUC recovery under synthetic data corruption,
and end-to-end throughput (rows/sec).
"""

import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score
from statgate_engine import StatGateEngine, GateConfig


def generate_benchmark_data(seed: int = 42):
    X, y = make_classification(
        n_samples=12000,
        n_features=15,
        n_informative=10,
        n_redundant=3,
        random_state=seed,
    )
    cols = [f"feat_{i}" for i in range(15)]
    df = pd.DataFrame(X, columns=cols)
    df["target"] = y

    train_ref = df.iloc[:6000].copy()
    clean_test = df.iloc[6000:9000].copy()
    corrupted_batch = df.iloc[9000:].copy().reset_index(drop=True)

    rng = np.random.default_rng(seed)
    n_corrupt = int(0.20 * len(corrupted_batch))
    corrupt_idx = rng.choice(len(corrupted_batch), size=n_corrupt, replace=False)

    is_corrupted = np.zeros(len(corrupted_batch), dtype=int)
    is_corrupted[corrupt_idx] = 1

    corrupted_batch.loc[corrupt_idx, "feat_0"] += rng.normal(6.5, 1.0, size=n_corrupt)
    corrupted_batch.loc[corrupt_idx, "feat_1"] *= -4.0
    corrupted_batch.loc[corrupt_idx, "feat_2"] = rng.uniform(15, 25, size=n_corrupt)
    corrupted_batch.loc[corrupt_idx, "target"] = 1 - corrupted_batch.loc[corrupt_idx, "target"]

    missing_subset = corrupt_idx[: n_corrupt // 3]
    corrupted_batch.loc[missing_subset, ["feat_3", "feat_4", "feat_5"]] = np.nan

    return train_ref, clean_test, corrupted_batch, is_corrupted, cols


def main():
    train_ref, clean_test, corrupted_batch, is_corrupted, feature_cols = generate_benchmark_data()

    gate = StatGateEngine(GateConfig(ks_alpha=0.01, psi_threshold=0.20))
    gate.fit(train_ref, feature_cols)

    _, _, clean_report = gate.evaluate_and_filter(clean_test)
    fer = clean_report.exclusion_rate * 100

    t0 = time.perf_counter()
    gated_train, excluded_rows, corrupt_report = gate.evaluate_and_filter(corrupted_batch)
    elapsed = time.perf_counter() - t0
    throughput = len(corrupted_batch) / elapsed

    predicted_corrupt = corrupted_batch.index.isin(excluded_rows.index).astype(int)
    tp = np.sum((predicted_corrupt == 1) & (is_corrupted == 1))
    fp = np.sum((predicted_corrupt == 1) & (is_corrupted == 0))
    fn = np.sum((predicted_corrupt == 0) & (is_corrupted == 1))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    clf_ungated = HistGradientBoostingClassifier(random_state=42)
    clf_ungated.fit(corrupted_batch[feature_cols], corrupted_batch["target"])
    preds_ungated = clf_ungated.predict(clean_test[feature_cols])
    probs_ungated = clf_ungated.predict_proba(clean_test[feature_cols])[:, 1]

    clf_gated = HistGradientBoostingClassifier(random_state=42)
    clf_gated.fit(gated_train[feature_cols], gated_train["target"])
    preds_gated = clf_gated.predict(clean_test[feature_cols])
    probs_gated = clf_gated.predict_proba(clean_test[feature_cols])[:, 1]

    f1_ungated = f1_score(clean_test["target"], preds_ungated)
    f1_gated = f1_score(clean_test["target"], preds_gated)
    auc_ungated = roc_auc_score(clean_test["target"], probs_ungated)
    auc_gated = roc_auc_score(clean_test["target"], probs_gated)

    print("=== StatGate-ML Benchmark Results ===")
    print(f"Drifted Features Detected   : {corrupt_report.drifted_features}")
    print(f"Clean Batch False Exclusion : {fer:.2f}%")
    print(f"Corruption Detection Prec.  : {precision:.4f} | Recall: {recall:.4f}")
    print(f"Downstream F1 (Ungated)     : {f1_ungated:.4f} -> (Gated): {f1_gated:.4f}")
    print(f"Downstream AUROC (Ungated)  : {auc_ungated:.4f} -> (Gated): {auc_gated:.4f}")
    print(f"Governance Throughput       : {throughput:,.0f} rows/sec")


if __name__ == "__main__":
    main()
