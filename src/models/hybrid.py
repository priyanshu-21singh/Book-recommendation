"""
Hybrid Recommender Module
==========================
Combines collaborative filtering (KNN cosine) and content-based filtering
(TF-IDF cosine similarity) using a configurable weighted blend.

Default weights: CF=60%, CB=40%.
Falls back to whichever system is available when one fails.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

from src.models.collaborative import CollaborativeFilter
from src.models.content_based import ContentBasedFilter

logger = logging.getLogger(__name__)


class HybridRecommender:
    """
    Hybrid (CF + CB) book recommender.

    Parameters
    ----------
    cf   : CollaborativeFilter instance
    cbf  : ContentBasedFilter instance
    cf_weight  : float, weight for collaborative scores  (default 0.6)
    cb_weight  : float, weight for content-based scores  (default 0.4)

    Usage
    -----
    hr = HybridRecommender(cf, cbf)
    recs = hr.recommend("The Da Vinci Code", n=8)
    """

    def __init__(
        self,
        cf: CollaborativeFilter,
        cbf: ContentBasedFilter,
        cf_weight: float = 0.6,
        cb_weight: float = 0.4,
    ) -> None:
        self._cf = cf
        self._cbf = cbf
        self._cf_w = cf_weight
        self._cb_w = cb_weight

    # ── Public API ───────────────────────────────────────────────────────────
    def recommend(
        self, book_title: str, n: int = 8
    ) -> List[Tuple[str, float, str]]:
        """
        Merge CF and CB recommendation lists into a single ranked result.

        Returns
        -------
        List of (title, hybrid_score, explanation) tuples.
        """
        # Fetch more candidates than needed so the merge is meaningful
        candidate_n = n * 3

        cf_results = self._safe_cf(book_title, candidate_n)
        cb_results = self._safe_cb(book_title, candidate_n)

        if not cf_results and not cb_results:
            return []

        # Build score dictionaries
        cf_scores = {t: s for t, s, _ in cf_results}
        cb_scores = {t: s for t, s, _ in cb_results}

        # Union of all candidate titles
        all_titles = set(cf_scores) | set(cb_scores)

        # Normalise each system's scores to [0, 1]
        cf_max = max(cf_scores.values()) if cf_scores else 1.0
        cb_max = max(cb_scores.values()) if cb_scores else 1.0

        scored = []
        for title in all_titles:
            cf_s = cf_scores.get(title, 0.0) / (cf_max or 1.0)
            cb_s = cb_scores.get(title, 0.0) / (cb_max or 1.0)

            # Determine dynamic weights based on data availability
            if cf_scores and cb_scores:
                hybrid = self._cf_w * cf_s + self._cb_w * cb_s
            elif cf_scores:
                hybrid = cf_s
            else:
                hybrid = cb_s

            explanation = self._explain(title, cf_s, cb_s)
            scored.append((title, round(hybrid, 4), explanation))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:n]

    def recommend_for_user(
        self, liked_titles: List[str], n: int = 8
    ) -> List[Tuple[str, float, str]]:
        """
        Personalised hybrid recommendations from a list of liked books.
        """
        results: dict[str, float] = {}
        explanations: dict[str, str] = {}

        for title in liked_titles:
            recs = self.recommend(title, n=n * 2)
            for rec_title, score, expl in recs:
                if rec_title in liked_titles:
                    continue
                if rec_title not in results:
                    results[rec_title] = 0.0
                    explanations[rec_title] = expl
                results[rec_title] += score

        if not results:
            return []

        max_score = max(results.values()) or 1.0
        ranked = [
            (t, round(s / max_score, 4), explanations[t])
            for t, s in sorted(results.items(), key=lambda x: x[1], reverse=True)
        ]
        return ranked[:n]

    # ── Helpers ──────────────────────────────────────────────────────────────
    def _safe_cf(self, title: str, n: int) -> list:
        try:
            return self._cf.recommend(title, n=n)
        except Exception as e:
            logger.warning("CF failed for '%s': %s", title, e)
            return []

    def _safe_cb(self, title: str, n: int) -> list:
        try:
            return self._cbf.recommend(title, n=n)
        except Exception as e:
            logger.warning("CB failed for '%s': %s", title, e)
            return []

    @staticmethod
    def _explain(title: str, cf_score: float, cb_score: float) -> str:
        if cf_score > 0.6 and cb_score > 0.4:
            return "🎯 Perfect match — loved by similar readers & highly content-similar"
        elif cf_score > 0.5:
            return "👥 Users like you frequently read this together"
        elif cb_score > 0.5:
            return "📖 Closely related content, themes, and style"
        else:
            return "✨ Recommended based on combined reading patterns & content analysis"
