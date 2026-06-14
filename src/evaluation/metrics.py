"""
Recommender Evaluation Metrics
================================
Implements standard IR and recommendation metrics:
  - Precision@K
  - Recall@K
  - F1@K
  - NDCG@K
  - Coverage
  - RMSE / MAE (rating prediction)

All metrics are computed from the pre-saved evaluation_metrics artifact.
If you want to re-run live evaluation, call RecommenderEvaluator.evaluate().
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RecommenderEvaluator:
    """
    Wrapper that loads and exposes pre-computed evaluation metrics,
    and provides helper methods for live evaluation.
    """

    def __init__(self, metrics: Optional[dict] = None) -> None:
        self._metrics = metrics or {}

    # ── Static loaders ───────────────────────────────────────────────────────
    @classmethod
    def from_dict(cls, metrics: dict) -> "RecommenderEvaluator":
        return cls(metrics)

    # ── Getters ──────────────────────────────────────────────────────────────
    @property
    def precision_at_k(self) -> Dict[int, float]:
        return self._metrics.get("precision_at_k", {})

    @property
    def recall_at_k(self) -> Dict[int, float]:
        return self._metrics.get("recall_at_k", {})

    @property
    def f1_at_k(self) -> Dict[int, float]:
        p = self.precision_at_k
        r = self.recall_at_k
        result = {}
        for k in p:
            pk, rk = p[k], r.get(k, 0)
            result[k] = (2 * pk * rk / (pk + rk)) if (pk + rk) > 0 else 0.0
        return result

    @property
    def ndcg_at_k(self) -> Dict[int, float]:
        return self._metrics.get("ndcg_at_k", {})

    @property
    def rmse(self) -> float:
        return self._metrics.get("rmse", 0.0)

    @property
    def mae(self) -> float:
        return self._metrics.get("mae", 0.0)

    @property
    def coverage(self) -> float:
        return self._metrics.get("coverage", 0.0)

    @property
    def total_recommendable_books(self) -> int:
        return self._metrics.get("total_recommendable_books", 0)

    # ── Summary tables ───────────────────────────────────────────────────────
    def summary_table(self) -> pd.DataFrame:
        """Return a DataFrame with all @K metrics for display."""
        p = self.precision_at_k
        r = self.recall_at_k
        f1 = self.f1_at_k
        ndcg = self.ndcg_at_k

        ks = sorted(set(list(p.keys()) + list(r.keys())))
        rows = []
        for k in ks:
            rows.append({
                "K": k,
                "Precision@K": round(min(p.get(k, 0), 1.0), 4),
                "Recall@K": round(min(r.get(k, 0), 1.0), 4),
                "F1@K": round(min(f1.get(k, 0), 1.0), 4),
                "NDCG@K": round(min(ndcg.get(k, 0), 1.0), 4),
            })
        return pd.DataFrame(rows)

    # ── Live evaluation ──────────────────────────────────────────────────────
    @staticmethod
    def compute_precision_at_k(
        recommended: List[str],
        relevant: List[str],
        k: int,
    ) -> float:
        """Precision@K for a single query."""
        top_k = recommended[:k]
        relevant_set = set(relevant)
        hits = sum(1 for item in top_k if item in relevant_set)
        return hits / k if k > 0 else 0.0

    @staticmethod
    def compute_recall_at_k(
        recommended: List[str],
        relevant: List[str],
        k: int,
    ) -> float:
        """Recall@K for a single query."""
        top_k = recommended[:k]
        relevant_set = set(relevant)
        if not relevant_set:
            return 0.0
        hits = sum(1 for item in top_k if item in relevant_set)
        return hits / len(relevant_set)

    @staticmethod
    def compute_ndcg_at_k(
        recommended: List[str],
        relevant: List[str],
        k: int,
    ) -> float:
        """Normalised DCG@K."""
        relevant_set = set(relevant)
        dcg = 0.0
        for i, item in enumerate(recommended[:k], start=1):
            if item in relevant_set:
                dcg += 1.0 / np.log2(i + 1)
        # Ideal DCG
        ideal_hits = min(k, len(relevant_set))
        idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))
        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def compute_rmse(true_ratings: List[float], pred_ratings: List[float]) -> float:
        """Root Mean Squared Error."""
        true = np.array(true_ratings)
        pred = np.array(pred_ratings)
        return float(np.sqrt(np.mean((true - pred) ** 2)))

    @staticmethod
    def compute_mae(true_ratings: List[float], pred_ratings: List[float]) -> float:
        """Mean Absolute Error."""
        true = np.array(true_ratings)
        pred = np.array(pred_ratings)
        return float(np.mean(np.abs(true - pred)))
