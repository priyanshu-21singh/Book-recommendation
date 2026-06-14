"""
Collaborative Filtering Module
================================
Item-item collaborative filtering using KNN with cosine similarity
on a user-item rating pivot matrix.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class CollaborativeFilter:
    """
    Item-based collaborative filtering via K-Nearest Neighbours.

    Parameters
    ----------
    model   : fitted sklearn NearestNeighbors (cosine, brute)
    pivot   : book × user rating DataFrame (742 × 888)

    Usage
    -----
    cf = CollaborativeFilter(loader.collab_model, loader.book_pivot)
    recs = cf.recommend("Harry Potter", n=5)
    """

    def __init__(self, model, pivot: pd.DataFrame) -> None:
        if model is None or pivot is None:
            raise ValueError("Collaborative model and pivot table must be provided. Run train.py first.")
        self._model = model
        self._pivot = pivot
        self._pivot_filled = pivot.fillna(0)
        self._titles: List[str] = list(pivot.index)
        self._title_to_idx = {t: i for i, t in enumerate(self._titles)}

    # ── Public API ───────────────────────────────────────────────────────────
    def recommend(
        self, book_title: str, n: int = 8
    ) -> List[Tuple[str, float, str]]:
        """
        Return top-n similar books.

        Returns
        -------
        List of (title, similarity_score, explanation) tuples.
        """
        if book_title not in self._title_to_idx:
            logger.warning("'%s' not in collaborative model index.", book_title)
            return []

        idx = self._title_to_idx[book_title]
        query_vec = self._pivot_filled.iloc[idx].values.reshape(1, -1)

        # Ask for n+1 neighbours (first result is the query book itself)
        k = min(n + 1, len(self._titles))
        distances, indices = self._model.kneighbors(query_vec, n_neighbors=k)

        results = []
        for dist, i in zip(distances[0], indices[0]):
            title = self._titles[i]
            if title == book_title:
                continue
            similarity = 1.0 - float(dist)           # cosine distance → similarity
            explanation = self._explain(book_title, title, similarity)
            results.append((title, round(similarity, 4), explanation))
            if len(results) == n:
                break

        return results

    def get_user_recommendations(
        self, liked_titles: List[str], n: int = 8
    ) -> List[Tuple[str, float, str]]:
        """
        Personalised recommendations given a list of books the user liked.
        Averages the feature vectors of liked books and finds nearest neighbours.
        """
        valid_indices = [
            self._title_to_idx[t]
            for t in liked_titles
            if t in self._title_to_idx
        ]
        if not valid_indices:
            return []

        # Average the feature vectors
        vecs = self._pivot_filled.iloc[valid_indices].values
        mean_vec = vecs.mean(axis=0).reshape(1, -1)

        k = min(n + len(valid_indices) + 1, len(self._titles))
        distances, indices = self._model.kneighbors(mean_vec, n_neighbors=k)

        excluded = set(liked_titles)
        results = []
        for dist, i in zip(distances[0], indices[0]):
            title = self._titles[i]
            if title in excluded:
                continue
            similarity = 1.0 - float(dist)
            explanation = f"👥 Users similar to you also loved this book"
            results.append((title, round(similarity, 4), explanation))
            if len(results) == n:
                break

        return results

    # ── Helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def _explain(source: str, target: str, similarity: float) -> str:
        if similarity > 0.80:
            return f"👥 Readers who loved «{source}» almost always read this"
        elif similarity > 0.50:
            return f"👥 Very popular with fans of «{source}»"
        else:
            return f"👥 Readers of «{source}» also enjoyed this"

    @property
    def available_titles(self) -> List[str]:
        return self._titles
