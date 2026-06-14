"""
Data Loader Module
==================
Centralized data loading, caching, and preprocessing for the
Book Recommendation System. All heavy I/O is done once at startup.
"""

from __future__ import annotations

import html
import logging
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Path resolution ──────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent          # src/data/
_ROOT = _HERE.parent.parent                       # project root
ARTIFACTS_DIR = _ROOT / "artifacts"


# ── Preprocessing helpers ─────────────────────────────────────────────────────
def _clean_text(val) -> str:
    """HTML-decode and strip a string value."""
    if not isinstance(val, str):
        return ""
    return html.unescape(val).strip()


def _fix_image_url(url) -> str:
    """Upgrade Amazon thumbnail URL to a larger image size."""
    if not isinstance(url, str) or not url.startswith("http"):
        return ""
    for suffix in ("LZZZZZZZ", "MZZZZZZZ", "SZZZZZZZ", "TZZZZZZZ"):
        url = url.replace(suffix, "L")
    return url


def _load_pkl(filename: str):
    path = ARTIFACTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Artifact not found: {path}\n"
            "Run `python train.py` first to generate all model artifacts."
        )
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ── Main DataLoader class ─────────────────────────────────────────────────────
class DataLoader:
    """
    Singleton data loader that caches all artifacts in memory.

    Usage
    -----
    loader = DataLoader.get_instance()
    loader.book_pivot         → pd.DataFrame (742 × 888)
    loader.final_ratings      → pd.DataFrame (487 671 × 9)
    loader.collab_model       → fitted sklearn.NearestNeighbors
    loader.content_model      → dict with TF-IDF + similarity matrix
    loader.statistics         → dict with popular/trending/all_books/stats
    loader.evaluation_metrics → dict with Precision@K, RMSE, MAE …
    """

    _instance: Optional["DataLoader"] = None

    # ── Singleton factory ────────────────────────────────────────────────────
    @classmethod
    def get_instance(cls) -> "DataLoader":
        if cls._instance is None:
            cls._instance = cls()
            cls._instance._load_all()
        return cls._instance

    # ── Internal loaders ─────────────────────────────────────────────────────
    def _load_all(self) -> None:
        logger.info("DataLoader: loading artifacts …")

        # Core (always present – pre-trained)
        self._book_pivot: pd.DataFrame = _load_pkl("book_pivot.pkl")
        self._book_titles: pd.Index = _load_pkl("books_model.pkl")

        raw_ratings: pd.DataFrame = _load_pkl("final_ratings.pkl")
        self._final_ratings: pd.DataFrame = self._clean_ratings(raw_ratings)

        # Optional (produced by train.py)
        self._collab_model = self._try_load("collab_model.pkl")
        self._content_model: Optional[dict] = self._try_load("content_model.pkl")
        self._statistics: Optional[dict] = self._try_load("statistics.pkl")
        self._evaluation_metrics: Optional[dict] = self._try_load("evaluation_metrics.pkl")

        logger.info("DataLoader: all artifacts loaded.")

    def _try_load(self, filename: str):
        try:
            return _load_pkl(filename)
        except FileNotFoundError:
            logger.warning("Optional artifact missing: %s (run train.py)", filename)
            return None

    @staticmethod
    def _clean_ratings(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["publisher"] = df["publisher"].apply(_clean_text)
        df["title"] = df["title"].apply(_clean_text)
        df["author"] = df["author"].apply(_clean_text)
        df["img_url"] = df["img_url"].apply(_fix_image_url)
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        return df

    # ── Public properties ────────────────────────────────────────────────────
    @property
    def book_pivot(self) -> pd.DataFrame:
        return self._book_pivot

    @property
    def book_titles(self) -> pd.Index:
        """Index of 742 books available for collaborative filtering."""
        return self._book_titles

    @property
    def final_ratings(self) -> pd.DataFrame:
        return self._final_ratings

    @property
    def collab_model(self):
        return self._collab_model

    @property
    def content_model(self) -> Optional[dict]:
        return self._content_model

    @property
    def statistics(self) -> Optional[dict]:
        return self._statistics

    @property
    def evaluation_metrics(self) -> Optional[dict]:
        return self._evaluation_metrics

    # ── Convenience helpers ──────────────────────────────────────────────────
    def get_book_info(self, title: str) -> dict:
        """Return metadata dict for a single book title."""
        mask = self._final_ratings["title"] == title
        subset = self._final_ratings[mask]
        if subset.empty:
            return {}
        row = subset.iloc[0]
        explicit = subset[subset["ratings"] > 0]
        return {
            "title": row["title"],
            "author": row["author"],
            "year": int(row["year"]) if pd.notna(row["year"]) else "N/A",
            "publisher": row["publisher"],
            "img_url": row["img_url"],
            "ISBN": row["ISBN"],
            "avg_rating": round(explicit["ratings"].mean(), 2) if not explicit.empty else 0.0,
            "num_ratings": int(explicit["ratings"].count()),
        }

    def get_books_info_bulk(self, titles: List[str]) -> List[dict]:
        """Batch version of get_book_info."""
        fr = self._final_ratings
        result = []
        for title in titles:
            subset = fr[fr["title"] == title]
            if subset.empty:
                result.append({"title": title, "author": "", "img_url": "",
                                "avg_rating": 0.0, "num_ratings": 0, "year": "N/A"})
            else:
                row = subset.iloc[0]
                explicit = subset[subset["ratings"] > 0]
                result.append({
                    "title": row["title"],
                    "author": row["author"],
                    "year": int(row["year"]) if pd.notna(row["year"]) else "N/A",
                    "publisher": row["publisher"],
                    "img_url": row["img_url"],
                    "ISBN": row["ISBN"],
                    "avg_rating": round(explicit["ratings"].mean(), 2) if not explicit.empty else 0.0,
                    "num_ratings": int(explicit["ratings"].count()),
                })
        return result

    def search_books(
        self,
        query: str,
        min_rating: float = 0.0,
        year_min: int = 1900,
        year_max: int = 2024,
        sort_by: str = "popularity",
        limit: int = 50,
    ) -> pd.DataFrame:
        """Full-text search across title and author fields."""
        fr = self._final_ratings
        q = query.strip().lower()

        # Filter
        mask = (
            (fr["title"].str.lower().str.contains(q, na=False))
            | (fr["author"].str.lower().str.contains(q, na=False))
        )
        filtered = fr[mask]

        if filtered.empty:
            return pd.DataFrame()

        # Aggregate per book
        explicit = filtered[filtered["ratings"] > 0]
        if explicit.empty:
            explicit = filtered

        agg = (
            explicit.groupby("title")
            .agg(
                avg_rating=("ratings", "mean"),
                num_ratings=("ratings", "count"),
                author=("author", "first"),
                year=("year", "first"),
                publisher=("publisher", "first"),
                img_url=("img_url", "first"),
                ISBN=("ISBN", "first"),
            )
            .reset_index()
        )

        # Year filter
        agg = agg[(agg["year"].isna()) | ((agg["year"] >= year_min) & (agg["year"] <= year_max))]

        # Rating filter
        agg = agg[agg["avg_rating"] >= min_rating]

        # Sort
        if sort_by == "popularity":
            agg = agg.sort_values("num_ratings", ascending=False)
        elif sort_by == "rating":
            agg = agg.sort_values("avg_rating", ascending=False)
        elif sort_by == "year":
            agg = agg.sort_values("year", ascending=False)
        elif sort_by == "title":
            agg = agg.sort_values("title")

        return agg.head(limit).reset_index(drop=True)
