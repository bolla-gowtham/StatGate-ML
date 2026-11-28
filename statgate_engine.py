"""
StatGate-ML: Automated Data Quality Gate & Concept Drift Governance Engine.
Translates non-parametric statistical testing, multivariate Mahalanobis geometry,
and ensemble anomaly detection into an automated pre-training and inference data filter.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EmpiricalCovariance


@dataclass
class GateConfig:
    ks_alpha: float = 0.01
    psi_threshold: float = 0.20
    mahalanobis_quantile: float = 0.99
    iforest_contamination: float = 0.05
    max_missing_ratio: float = 0.10
    n_bins: int = 10
    random_state: int = 42


@dataclass
class GovernanceReport:
    total_rows: int
    included_rows: int
    excluded_rows: int
    exclusion_rate: float
    drifted_features: List[str]
    psi_scores: Dict[str, float]
    ks_pvalues: Dict[str, float]
    exclusion_reasons: Dict[str, int] = field(default_factory=dict)


class StatGateEngine:
    """
    Production-ready statistical data quality and distribution shift gate.
    Evaluates incoming batches against a reference baseline and recommends
    row-level inclusion/exclusion decisions with auditable diagnostics.
    """

    def __init__(self, config: Optional[GateConfig] = None):
        self.config = config or GateConfig()
        self.feature_cols: List[str] = []
        self.ref_data: Optional[pd.DataFrame] = None
        self.bin_edges: Dict[str, np.ndarray] = {}
        self.ref_histograms: Dict[str, np.ndarray] = {}
        self.cov_estimator = EmpiricalCovariance(assume_centered=False)
        self.mahalanobis_cutoff: float = 0.0
        self.iforest = IsolationForest(
            contamination=self.config.iforest_contamination,
            random_state=self.config.random_state,
            n_jobs=-1,
        )
        self.is_fitted: bool = False

    def fit(self, reference_df: pd.DataFrame, feature_cols: List[str]) -> "StatGateEngine":
        """Fits reference distributions, covariance geometry, and isolation boundaries."""
        self.feature_cols = feature_cols
        clean_ref = reference_df[feature_cols].dropna().copy()
        self.ref_data = clean_ref

        for col in feature_cols:
            vals = clean_ref[col].values
            quantiles = np.linspace(0, 100, self.config.n_bins + 1)
            edges = np.unique(np.percentile(vals, quantiles))
            if len(edges) < 3:
                edges = np.linspace(vals.min() - 1e-5, vals.max() + 1e-5, self.config.n_bins + 1)
            edges[0] = -np.inf
            edges[-1] = np.inf
            self.bin_edges[col] = edges

            counts, _ = np.histogram(vals, bins=edges)
            probs = np.clip(counts / len(vals), 1e-6, 1.0)
            self.ref_histograms[col] = probs

        X_ref = clean_ref.values
        self.cov_estimator.fit(X_ref)
        ref_mdist = self.cov_estimator.mahalanobis(X_ref)
        self.mahalanobis_cutoff = float(np.quantile(ref_mdist, self.config.mahalanobis_quantile))

        self.iforest.fit(X_ref)
        self.is_fitted = True
        return self

    def _compute_psi(self, col: str, series: pd.Series) -> float:
        """Calculates Population Stability Index (PSI) between reference and target batch."""
        vals = series.dropna().values
        if len(vals) == 0:
            return np.inf
        edges = self.bin_edges[col]
        counts, _ = np.histogram(vals, bins=edges)
        target_probs = np.clip(counts / len(vals), 1e-6, 1.0)
        ref_probs = self.ref_histograms[col]
        psi = np.sum((target_probs - ref_probs) * np.log(target_probs / ref_probs))
        return float(psi)

    def evaluate_and_filter(
        self, incoming_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, GovernanceReport]:
        """
        Audits incoming batch for feature-level covariate shift and row-level corruption.
        Returns (included_df, excluded_df, GovernanceReport).
        """
        if not self.is_fitted:
            raise RuntimeError("StatGateEngine must be fitted on reference data first.")

        n_rows = len(incoming_df)
        psi_scores: Dict[str, float] = {}
        ks_pvalues: Dict[str, float] = {}
        drifted_features: List[str] = []

        for col in self.feature_cols:
            ref_vals = self.ref_data[col].values
            inc_vals = incoming_df[col].dropna().values
            if len(inc_vals) > 0:
                _, p_val = stats.ks_2samp(ref_vals, inc_vals)
                psi = self._compute_psi(col, incoming_df[col])
            else:
                p_val, psi = 0.0, np.inf

            ks_pvalues[col] = float(p_val)
            psi_scores[col] = float(psi)
            if p_val < self.config.ks_alpha or psi > self.config.psi_threshold:
                drifted_features.append(col)

        X_sub = incoming_df[self.feature_cols]
        missing_frac = X_sub.isna().mean(axis=1)
        mask_missing = missing_frac > self.config.max_missing_ratio

        X_filled = X_sub.fillna(self.ref_data.median()).values
        mdist = self.cov_estimator.mahalanobis(X_filled)
        mask_mahalanobis = mdist > self.mahalanobis_cutoff

        iforest_preds = self.iforest.predict(X_filled)
        mask_iforest = iforest_preds == -1

        exclude_mask = mask_missing | (mask_mahalanobis & mask_iforest)

        reasons = {
            "excessive_missingness": int(mask_missing.sum()),
            "mahalanobis_outlier": int(mask_mahalanobis.sum()),
            "iforest_outlier": int(mask_iforest.sum()),
            "consensus_excluded": int(exclude_mask.sum()),
        }

        included_df = incoming_df.loc[~exclude_mask].copy()
        excluded_df = incoming_df.loc[exclude_mask].copy()

        report = GovernanceReport(
            total_rows=n_rows,
            included_rows=len(included_df),
            excluded_rows=len(excluded_df),
            exclusion_rate=round(len(excluded_df) / max(n_rows, 1), 4),
            drifted_features=drifted_features,
            psi_scores=psi_scores,
            ks_pvalues=ks_pvalues,
            exclusion_reasons=reasons,
        )
        return included_df, excluded_df, report
