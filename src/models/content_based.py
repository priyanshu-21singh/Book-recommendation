"""
Content-Based Filtering Module
================================
TF-IDF vectorization of book metadata (title + author + publisher)
with cosine similarity for item-to-item content recommendations.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ContentBasedFilter:
    """
    Content-based recommender using pre-computed TF-IDF cosine similarity.

    Parameters
    ----------
    content_model : dict produced by train.py with keys:
        - 'similarity_matrix'  : np.ndarray (N×N)
        - 'books_meta'         : pd.DataFrame with title, author, publisher, …
        - 'title_to_idx'       : dict[str, int]

    Usage
    -----
    cbf = ContentBasedFilter(loader.content_model)
    recs = cbf.recommend("The Da Vinci Code", n=5)
    """

    def __init__(self, content_model: dict) -> None:
        if content_model is None:
            raise ValueError("Content model not found. Run train.py first.")
        self._sim_matrix: np.ndarray = content_model["similarity_matrix"]
        self._books_meta: pd.DataFrame = content_model["books_meta"]
        self._title_to_idx: dict = content_model["title_to_idx"]
        self._idx_to_title: dict = {v: k for k, v in self._title_to_idx.items()}

    # ── Public API ───────────────────────────────────────────────────────────
    def recommend(
        self, book_title: str, n: int = 8
    ) -> List[Tuple[str, float, str]]:
        """
        Return top-n content-similar books.

        Returns
        -------
        List of (title, similarity_score, explanation) tuples.
        """
        if book_title not in self._title_to_idx:
            logger.warning("'%s' not in content model index.", book_title)
            return []

        idx = self._title_to_idx[book_title]
        sim_scores = self._sim_matrix[idx]

        # Sort descending, exclude self (score == 1.0 at own index)
        ranked_indices = np.argsort(sim_scores)[::-1]
        results = []

        for i in ranked_indices:
            if i == idx:
                continue
            title = self._idx_to_title.get(i)
            if title is None or title == book_title:
                continue
            score = float(sim_scores[i])
            explanation = self._explain(book_title, i, score)
            results.append((title, round(score, 4), explanation))
            if len(results) == n:
                break

        return results

    def get_metadata(self, title: str) -> dict:
        """Return book metadata from content model index."""
        if title not in self._title_to_idx:
            return {}
        idx = self._title_to_idx[title]
        row = self._books_meta.iloc[idx]
        return {
            "title": row.get("title", ""),
            "author": row.get("author", ""),
            "publisher": row.get("publisher", ""),
            "year": row.get("year", "N/A"),
            "img_url": row.get("img_url", ""),
            "ISBN": row.get("ISBN", ""),
        }

    # ── Helpers ──────────────────────────────────────────────────────────────
    def _explain(self, source: str, target_idx: int, score: float) -> str:
        meta = self._books_meta.iloc[target_idx]
        source_meta_idx = self._title_to_idx.get(source)
        
        reason_parts = []
        if source_meta_idx is not None:
            src_row = self._books_meta.iloc[source_meta_idx]
            # Same author?
            if (meta.get("author") and src_row.get("author") and
                    meta["author"].lower() == src_row["author"].lower()):
                reason_parts.append("same author")
            # Same publisher?
            if (meta.get("publisher") and src_row.get("publisher") and
                    meta["publisher"].lower() == src_row["publisher"].lower()):
                reason_parts.append("same publisher")

        if score > 0.70:
            return f"📖 Highly similar — {', '.join(reason_parts) or 'matching title & genre keywords'}"
        elif score > 0.40:
            return f"📖 Similar content — {', '.join(reason_parts) or 'shared themes & keywords'}"
        else:
            return f"📖 Related genre & writing style"

    @property
    def available_titles(self) -> List[str]:
        return list(self._title_to_idx.keys())
