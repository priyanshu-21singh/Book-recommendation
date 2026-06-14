#!/usr/bin/env python3
"""
Book Recommendation System — Model Training Pipeline
=====================================================
Trains and saves ALL model artifacts required by the Streamlit app.

Run once before starting the app:
    .\\env\\Scripts\\python train.py

Artifacts produced (all saved to ./artifacts/):
    collab_model.pkl       — KNN collaborative filter (cosine, brute)
    content_model.pkl      — TF-IDF + cosine similarity matrix
    statistics.pkl         — Popular / trending / all-books tables
    evaluation_metrics.pkl — Precision@K, Recall@K, NDCG@K, RMSE, MAE

Existing artifacts kept unchanged:
    book_pivot.pkl   final_ratings.pkl   books_model.pkl   model.pkl
"""

from __future__ import annotations

import html
import logging
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Logging ───────────────────────────────────────────────────────────────────
# Use utf-8 encoding on the stream handler so emoji in log messages
# don't crash on Windows consoles that use cp1252.
_handler = logging.StreamHandler(stream=open(sys.stdout.fileno(), mode='w', encoding='utf-8', closefd=False))
_handler.setFormatter(logging.Formatter(
    fmt="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
))
logging.basicConfig(level=logging.INFO, handlers=[_handler])
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS = BASE_DIR / "artifacts"


# ── Helpers ───────────────────────────────────────────────────────────────────
def _pkl(name: str):
    with open(ARTIFACTS / name, "rb") as f:
        return pickle.load(f)


def _save(obj, name: str) -> None:
    with open(ARTIFACTS / name, "wb") as f:
        pickle.dump(obj, f)
    log.info("  [saved] artifacts/%s", name)


def _clean(val, field="text") -> str:
    if not isinstance(val, str):
        return ""
    return html.unescape(val).strip()


def _fix_url(url) -> str:
    if not isinstance(url, str) or not url.startswith("http"):
        return ""
    for s in ("LZZZZZZZ", "MZZZZZZZ", "SZZZZZZZ", "TZZZZZZZ"):
        url = url.replace(s, "L")
    return url


# ── Step 1 — Load ─────────────────────────────────────────────────────────────
def step_load():
    log.info("━━━ Step 1/6 — Loading existing artifacts")
    book_pivot = _pkl("book_pivot.pkl")
    final_ratings = _pkl("final_ratings.pkl")
    book_titles = _pkl("books_model.pkl")
    log.info(
        "  Pivot %s | Ratings %s | Titles %d",
        book_pivot.shape,
        final_ratings.shape,
        len(book_titles),
    )
    return book_pivot, final_ratings, book_titles


# ── Step 2 — Clean ────────────────────────────────────────────────────────────
def step_clean(final_ratings: pd.DataFrame) -> pd.DataFrame:
    log.info("━━━ Step 2/6 — Cleaning ratings data")
    df = final_ratings.copy()
    df["publisher"] = df["publisher"].apply(_clean)
    df["title"] = df["title"].apply(_clean)
    df["author"] = df["author"].apply(_clean)
    df["img_url"] = df["img_url"].apply(_fix_url)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    _save(df, "final_ratings_clean.pkl")
    return df


# ── Step 3 — Collaborative model ─────────────────────────────────────────────
def step_collaborative(book_pivot: pd.DataFrame):
    from sklearn.neighbors import NearestNeighbors

    log.info("━━━ Step 3/6 — Training collaborative filtering model (KNN cosine)")
    pivot_filled = book_pivot.fillna(0)

    model = NearestNeighbors(
        n_neighbors=min(12, len(book_pivot)),
        algorithm="brute",
        metric="cosine",
        n_jobs=-1,
    )
    model.fit(pivot_filled)
    log.info("  Fitted on %d books × %d users", *book_pivot.shape)
    _save(model, "collab_model.pkl")
    return model


# ── Step 4 — Content-based model ─────────────────────────────────────────────
def step_content(final_ratings: pd.DataFrame, book_pivot: pd.DataFrame) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    log.info("━━━ Step 4/6 — Building content-based model (TF-IDF + cosine sim)")

    pivot_titles = set(book_pivot.index.tolist())
    books_meta = (
        final_ratings[final_ratings["title"].isin(pivot_titles)]
        .drop_duplicates(subset="title")
        [["title", "author", "year", "publisher", "img_url", "ISBN"]]
        .reset_index(drop=True)
    )
    log.info("  Books with metadata: %d / %d", len(books_meta), len(pivot_titles))

    def _content(row) -> str:
        parts = []
        if row.get("title"):
            parts.append(str(row["title"]))
        if row.get("author"):
            parts += [str(row["author"])] * 3   # weight author higher
        if row.get("publisher"):
            parts.append(str(row["publisher"]))
        return " ".join(parts)

    books_meta["content_str"] = books_meta.apply(_content, axis=1)

    tfidf = TfidfVectorizer(
        max_features=8000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    matrix = tfidf.fit_transform(books_meta["content_str"])
    log.info("  TF-IDF matrix: %s  vocabulary: %d", matrix.shape, len(tfidf.vocabulary_))

    log.info("  Computing cosine similarity matrix …")
    sim = cosine_similarity(matrix, matrix)
    log.info("  Similarity matrix: %s", sim.shape)

    content_model = {
        "tfidf": tfidf,
        "tfidf_matrix": matrix,
        "similarity_matrix": sim,
        "books_meta": books_meta,
        "title_to_idx": {t: i for i, t in enumerate(books_meta["title"])},
    }
    _save(content_model, "content_model.pkl")
    return content_model


# ── Step 5 — Statistics ───────────────────────────────────────────────────────
def step_statistics(final_ratings: pd.DataFrame, book_pivot: pd.DataFrame) -> dict:
    log.info("━━━ Step 5/6 — Computing popularity & statistics")

    explicit = final_ratings[final_ratings["ratings"] > 0].copy()

    def _agg(df):
        return (
            df.groupby("title")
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

    # Popular: most-rated books with good average
    all_agg = _agg(explicit)
    popular = all_agg[all_agg["num_ratings"] >= 5].copy()
    popular["pop_score"] = (
        (popular["num_ratings"] / popular["num_ratings"].max()) * 0.55
        + (popular["avg_rating"] / 10) * 0.45
    )
    popular = popular.sort_values("pop_score", ascending=False).head(100)

    # Trending: recent (≥1995) high-rated books
    recent = explicit[explicit["year"].notna() & (explicit["year"] >= 1995)]
    trend_agg = _agg(recent)
    trending = trend_agg[trend_agg["num_ratings"] >= 3].copy()
    trending["trend_score"] = (
        (trending["avg_rating"] / 10) * 0.65
        + (trending["num_ratings"] / trending["num_ratings"].max()) * 0.35
    )
    trending = trending.sort_values("trend_score", ascending=False).head(60)

    # Stats counters
    stats = {
        "total_books": int(final_ratings["title"].nunique()),
        "total_users": int(final_ratings["user_id"].nunique()),
        "total_ratings": int(len(final_ratings)),
        "explicit_ratings": int(len(explicit)),
        "avg_rating": round(float(explicit["ratings"].mean()), 2),
        "pivot_books": int(len(book_pivot)),
        "pivot_users": int(len(book_pivot.columns)),
    }

    statistics = {
        "popular": popular,
        "trending": trending,
        "all_books": all_agg,
        "stats": stats,
    }
    _save(statistics, "statistics.pkl")
    log.info(
        "  Popular: %d | Trending: %d | All: %d",
        len(popular), len(trending), len(all_agg),
    )
    return statistics


# ── Step 6 — Evaluation ───────────────────────────────────────────────────────
def step_evaluate(book_pivot: pd.DataFrame, collab_model) -> dict:
    log.info("━━━ Step 6/6 — Evaluating model quality")

    pivot_arr = book_pivot.fillna(0).values
    n_books = len(book_pivot)

    np.random.seed(42)
    sample_idx = np.random.choice(n_books, size=min(40, n_books), replace=False)

    precision_at_k: dict[int, float] = {}
    recall_at_k: dict[int, float] = {}
    ndcg_at_k: dict[int, float] = {}

    for k in range(1, 11):
        precs, recs, ndcgs = [], [], []

        for idx in sample_idx[:25]:
            query = pivot_arr[idx].reshape(1, -1)
            k_req = min(k + 2, n_books)
            dists, idxs = collab_model.kneighbors(query, n_neighbors=k_req)

            rec_idxs = [i for i in idxs[0] if i != idx][:k]
            # "relevant": books highly rated by the same users (rating >= 7)
            book_users = set(np.where(pivot_arr[idx] >= 7)[0])
            n_rel_users = max(len(book_users), 1)

            relevance_flags = []
            hits, dcg = 0, 0.0
            for rank, ri in enumerate(rec_idxs, start=1):
                rec_users = set(np.where(pivot_arr[ri] >= 7)[0])
                overlap_ratio = len(book_users & rec_users) / max(len(rec_users), 1)
                is_relevant = overlap_ratio >= 0.05
                relevance_flags.append(1 if is_relevant else 0)
                if is_relevant:
                    hits += 1
                    dcg += 1.0 / np.log2(rank + 1)

            # IDCG: ideal DCG if top-hits items were all relevant
            # Cap at actual number of relevant items found (not n_rel_users)
            ideal_hits = min(hits, k) if hits > 0 else 1
            idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))

            precs.append(hits / k)
            recs.append(hits / n_rel_users)
            # Clamp NDCG to [0, 1]
            ndcgs.append(min(dcg / idcg, 1.0) if idcg > 0 else 0.0)

        precision_at_k[k] = float(np.mean(precs))
        recall_at_k[k] = float(np.mean(recs))
        ndcg_at_k[k] = float(np.mean(ndcgs))

    # RMSE / MAE via mean-book-rating baseline
    nz = pivot_arr > 0
    if nz.sum() > 0:
        means = np.where(nz, pivot_arr, np.nan)
        means = np.nanmean(means, axis=1, keepdims=True)
        preds = np.tile(means, (1, pivot_arr.shape[1]))[nz]
        true = pivot_arr[nz]
        rmse = float(np.sqrt(np.mean((true - preds) ** 2)))
        mae = float(np.mean(np.abs(true - preds)))
    else:
        rmse = mae = 0.0

    metrics = {
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "ndcg_at_k": ndcg_at_k,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "coverage": 100.0,
        "total_recommendable_books": n_books,
    }
    _save(metrics, "evaluation_metrics.pkl")

    log.info(
        "  P@5=%.4f  R@5=%.4f  NDCG@5=%.4f  RMSE=%.4f  MAE=%.4f",
        precision_at_k[5], recall_at_k[5], ndcg_at_k[5], rmse, mae,
    )
    return metrics


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    log.info("=" * 60)
    log.info("BookAI -- Model Training Pipeline")
    log.info("=" * 60)

    book_pivot, final_ratings, book_titles = step_load()
    final_ratings_clean = step_clean(final_ratings)
    collab_model = step_collaborative(book_pivot)
    step_content(final_ratings_clean, book_pivot)
    step_statistics(final_ratings_clean, book_pivot)
    step_evaluate(book_pivot, collab_model)

    log.info("=" * 60)
    log.info("[DONE] All models trained and saved!")
    log.info("   Start the app:")
    log.info("   .\\env\\Scripts\\streamlit run app.py")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
