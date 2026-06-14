"""
BookAI — Analytics & Evaluation Dashboard (Streamlit 1.36+ compatible)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.app_utils import inject_css, init_session_state, sidebar_logo, sidebar_user_panel
from src.data.loader import DataLoader
from src.evaluation.metrics import RecommenderEvaluator

st.set_page_config(
    page_title="Analytics — BookAI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()
init_session_state()

with st.sidebar:
    sidebar_logo()
    sidebar_user_panel()

@st.cache_resource(show_spinner=False)
def get_loader() -> DataLoader:
    return DataLoader.get_instance()

loader = get_loader()
ev_metrics = loader.evaluation_metrics
stats_data = loader.statistics

st.html("""
<div style="padding:30px 0 20px;">
  <div style="color:#a78bfa;font-size:12px;font-weight:700;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;">
    Model Intelligence
  </div>
  <h1 style="font-size:36px;font-weight:900;color:#f1f5f9;letter-spacing:-.5px;margin-bottom:8px;">
    📊 Analytics &amp; Evaluation
  </h1>
  <p style="color:#94a3b8;font-size:15px;">
    Model performance metrics, dataset statistics, and algorithm comparisons.
  </p>
</div>
""")

# ── Matplotlib style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#12121f",
    "axes.facecolor":   "#1a1a2e",
    "axes.edgecolor":   "#2d2d50",
    "axes.labelcolor":  "#94a3b8",
    "text.color":       "#f1f5f9",
    "xtick.color":      "#94a3b8",
    "ytick.color":      "#94a3b8",
    "grid.color":       "#2d2d50",
    "grid.alpha":       0.5,
    "font.family":      "DejaVu Sans",
    "axes.spines.top":  False,
    "axes.spines.right":False,
})
PURPLE = "#7c3aed"
PINK   = "#ec4899"
BLUE   = "#3b82f6"
GREEN  = "#10b981"
ORANGE = "#f59e0b"

tab1, tab2, tab3, tab4 = st.tabs([
    "🏆 Model Metrics",
    "📈 Precision & Recall",
    "📚 Dataset Insights",
    "🏅 Top Books",
])

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — MODEL METRICS
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if ev_metrics is None:
        st.warning("Run `python train.py` first to generate evaluation metrics.")
    else:
        ev = RecommenderEvaluator.from_dict(ev_metrics)

        st.html('<div style="color:#a78bfa;font-size:12px;font-weight:700;letter-spacing:1px;text-transform:uppercase;margin:20px 0 10px;">Key Performance Indicators</div>')

        c1, c2, c3, c4, c5 = st.columns(5)
        p5 = ev.precision_at_k.get(5, 0)
        r5 = ev.recall_at_k.get(5, 0)
        f5 = ev.f1_at_k.get(5, 0)
        n5 = ev.ndcg_at_k.get(5, 0)

        c1.metric("Precision@5", f"{p5:.4f}", help="Fraction of top-5 recs that are relevant")
        c2.metric("Recall@5", f"{r5:.4f}", help="Fraction of relevant books in top-5")
        c3.metric("F1@5", f"{f5:.4f}", help="Harmonic mean of Precision and Recall")
        c4.metric("NDCG@5", f"{n5:.4f}", help="Ranking quality — 1.0 is perfect")
        c5.metric("RMSE", f"{ev.rmse:.4f}", help="Rating prediction error")

        st.write("")
        c6, c7, _ = st.columns([1, 1, 3])
        c6.metric("MAE", f"{ev.mae:.4f}", help="Mean Absolute Error")
        c7.metric("Coverage", f"{ev.coverage:.0f}%", help="% of catalogue covered")

        st.write("")
        st.html('<div style="color:#a78bfa;font-size:12px;font-weight:700;letter-spacing:1px;text-transform:uppercase;margin-bottom:10px;">All @K Metrics</div>')
        df_table = ev.summary_table()
        st.dataframe(
            df_table.style
            .format("{:.4f}", subset=["Precision@K", "Recall@K", "F1@K", "NDCG@K"])
            .background_gradient(cmap="Purples", subset=["Precision@K", "Recall@K"])
            .set_properties(**{"text-align": "center"}),
            use_container_width=True,
            hide_index=True,
        )

        st.write("")
        with st.expander("About These Metrics"):
            st.markdown("""
| Metric | Definition |
|---|---|
| **Precision@K** | Fraction of top-K recommended books that are "relevant" |
| **Recall@K** | Fraction of all relevant books that appear in top-K |
| **F1@K** | Harmonic mean of Precision@K and Recall@K |
| **NDCG@K** | Ranking quality — rewards relevant items ranked higher (0–1) |
| **RMSE** | Root Mean Squared Error of rating predictions |
| **MAE** | Mean Absolute Error of rating predictions |
| **Coverage** | % of the book catalogue the system can recommend from |
""")

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — PRECISION & RECALL CHARTS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    if ev_metrics is None:
        st.warning("Run `python train.py` first to generate evaluation metrics.")
    else:
        ev = RecommenderEvaluator.from_dict(ev_metrics)
        ks = sorted(ev.precision_at_k.keys())
        p_vals = [ev.precision_at_k[k] for k in ks]
        r_vals = [ev.recall_at_k[k] for k in ks]
        f_vals = [ev.f1_at_k[k] for k in ks]
        n_vals = [min(ev.ndcg_at_k.get(k, 0), 1.0) for k in ks]

        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(ks, p_vals, "o-", color=PURPLE, linewidth=2.5, markersize=7, label="Precision@K")
            ax.plot(ks, r_vals, "s-", color=BLUE, linewidth=2.5, markersize=7, label="Recall@K")
            ax.plot(ks, f_vals, "^-", color=GREEN, linewidth=2.5, markersize=7, label="F1@K")
            ax.fill_between(ks, p_vals, alpha=0.15, color=PURPLE)
            ax.fill_between(ks, r_vals, alpha=0.10, color=BLUE)
            ax.set_xlabel("K (# Recommendations)", fontsize=11)
            ax.set_ylabel("Score", fontsize=11)
            ax.set_title("Precision, Recall & F1 @ K", fontsize=13, fontweight="bold", color="#f1f5f9")
            ax.legend(framealpha=0.2, facecolor="#1a1a2e", edgecolor="#2d2d50")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.set_ylim(0, 1.1)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            colors = [PURPLE, BLUE, GREEN, ORANGE, PINK, PURPLE, BLUE, GREEN, ORANGE, PINK]
            bars = ax.bar(ks, n_vals, color=colors[:len(ks)], alpha=0.85, width=0.6)
            ax.plot(ks, n_vals, "o-", color="#f1f5f9", linewidth=1.5, markersize=5)
            for bar, val in zip(bars, n_vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f"{val:.3f}", ha="center", va="bottom", fontsize=8, color="#94a3b8")
            ax.set_xlabel("K (# Recommendations)", fontsize=11)
            ax.set_ylabel("NDCG Score", fontsize=11)
            ax.set_title("NDCG @ K (Ranking Quality)", fontsize=13, fontweight="bold", color="#f1f5f9")
            ax.grid(True, linestyle="--", alpha=0.4, axis="y")
            ax.set_ylim(0, 1.2)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        st.write("")
        c3, c4, _ = st.columns([1, 1, 2])
        with c3:
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.barh(["Model RMSE"], [ev.rmse], color=PURPLE, height=0.4, alpha=0.85)
            ax.barh(["Baseline (5.0)"], [5.0], color="#2d2d50", height=0.4, alpha=0.5)
            ax.set_xlim(0, 10)
            ax.set_title("RMSE vs Baseline", fontsize=12, fontweight="bold", color="#f1f5f9")
            ax.set_xlabel("Error (lower = better)", fontsize=10)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        with c4:
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.barh(["Model MAE"], [ev.mae], color=BLUE, height=0.4, alpha=0.85)
            ax.barh(["Baseline (5.0)"], [5.0], color="#2d2d50", height=0.4, alpha=0.5)
            ax.set_xlim(0, 10)
            ax.set_title("MAE vs Baseline", fontsize=12, fontweight="bold", color="#f1f5f9")
            ax.set_xlabel("Error (lower = better)", fontsize=10)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — DATASET INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    if stats_data is None:
        st.warning("Run `python train.py` first to generate statistics.")
    else:
        s = stats_data["stats"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Books", f"{s.get('total_books', 0):,}")
        c2.metric("Total Users", f"{s.get('total_users', 0):,}")
        c3.metric("Total Ratings", f"{s.get('total_ratings', 0):,}")
        c4.metric("Avg Rating", f"{s.get('avg_rating', 0):.2f} / 10")

        st.write("")
        c5, c6 = st.columns(2)
        c5.metric("CF Model Books", f"{s.get('pivot_books', 0):,}")
        c6.metric("CF Model Users", f"{s.get('pivot_users', 0):,}")

        all_books = stats_data.get("all_books")
        if all_books is not None and len(all_books) > 0:
            st.write("")
            c1, c2 = st.columns(2)
            with c1:
                fig, ax = plt.subplots(figsize=(6, 4))
                avg_ratings = all_books["avg_rating"].dropna()
                ax.hist(avg_ratings, bins=20, color=PURPLE, alpha=0.8, edgecolor="#0a0a14")
                ax.set_xlabel("Average Book Rating", fontsize=11)
                ax.set_ylabel("Number of Books", fontsize=11)
                ax.set_title("Distribution of Average Ratings", fontsize=13, fontweight="bold", color="#f1f5f9")
                ax.grid(True, linestyle="--", alpha=0.4, axis="y")
                ax.axvline(avg_ratings.mean(), color=ORANGE, linestyle="--", linewidth=1.5, label=f"Mean: {avg_ratings.mean():.2f}")
                ax.legend(framealpha=0.2, facecolor="#1a1a2e", edgecolor="#2d2d50")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

            with c2:
                fig, ax = plt.subplots(figsize=(6, 4))
                n_ratings_log = np.log1p(all_books["num_ratings"].dropna())
                ax.hist(n_ratings_log, bins=30, color=BLUE, alpha=0.8, edgecolor="#0a0a14")
                ax.set_xlabel("log(1 + Number of Ratings)", fontsize=11)
                ax.set_ylabel("Number of Books", fontsize=11)
                ax.set_title("Rating Count Distribution (log scale)", fontsize=13, fontweight="bold", color="#f1f5f9")
                ax.grid(True, linestyle="--", alpha=0.4, axis="y")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

            year_data = all_books[all_books["year"].notna() & (all_books["year"] >= 1900) & (all_books["year"] <= 2010)]
            if not year_data.empty:
                st.write("")
                fig, ax = plt.subplots(figsize=(12, 4))
                year_counts = year_data["year"].value_counts().sort_index()
                ax.bar(year_counts.index, year_counts.values, color=GREEN, alpha=0.75, width=0.8)
                ax.set_xlabel("Publication Year", fontsize=11)
                ax.set_ylabel("Number of Books", fontsize=11)
                ax.set_title("Books Published Per Year", fontsize=13, fontweight="bold", color="#f1f5f9")
                ax.grid(True, linestyle="--", alpha=0.4, axis="y")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — TOP BOOKS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    if stats_data is None:
        st.warning("Run `python train.py` first.")
    else:
        all_books = stats_data.get("all_books")
        if all_books is not None:
            c1, c2 = st.columns(2)
            with c1:
                top_popular = all_books.nlargest(10, "num_ratings")[["title", "num_ratings", "avg_rating"]]
                fig, ax = plt.subplots(figsize=(6, 5))
                colors = [PURPLE, BLUE, GREEN, ORANGE, PINK]*2
                bars = ax.barh(
                    [str(t)[:30] for t in top_popular["title"]][::-1],
                    top_popular["num_ratings"].values[::-1],
                    color=colors[:10], alpha=0.85,
                )
                ax.set_xlabel("Number of Ratings", fontsize=10)
                ax.set_title("Top 10 Most Rated Books", fontsize=12, fontweight="bold", color="#f1f5f9")
                ax.grid(True, linestyle="--", alpha=0.4, axis="x")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

            with c2:
                top_rated = all_books[all_books["num_ratings"] >= 10].nlargest(10, "avg_rating")[["title", "avg_rating", "num_ratings"]]
                fig, ax = plt.subplots(figsize=(6, 5))
                bars = ax.barh(
                    [str(t)[:30] for t in top_rated["title"]][::-1],
                    top_rated["avg_rating"].values[::-1],
                    color=[ORANGE, GREEN, BLUE, PURPLE, PINK]*2, alpha=0.85,
                )
                ax.set_xlabel("Average Rating", fontsize=10)
                ax.set_xlim(0, 10.5)
                ax.set_title("Top 10 Highest Rated Books", fontsize=12, fontweight="bold", color="#f1f5f9")
                ax.grid(True, linestyle="--", alpha=0.4, axis="x")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

            st.write("")
            author_stats = (
                all_books.groupby("author")
                .agg(num_books=("title", "count"), avg_rating=("avg_rating", "mean"))
                .sort_values("num_books", ascending=False)
                .head(12)
                .reset_index()
            )
            fig, ax = plt.subplots(figsize=(12, 4))
            x = range(len(author_stats))
            colors12 = [PURPLE, BLUE, GREEN, ORANGE, PINK]*3
            bars = ax.bar(x, author_stats["num_books"], color=colors12, alpha=0.85, width=0.6)
            ax.set_xticks(x)
            ax.set_xticklabels(
                [str(a)[:18] for a in author_stats["author"]],
                rotation=35, ha="right", fontsize=9,
            )
            ax.set_ylabel("Number of Books", fontsize=11)
            ax.set_title("Top 12 Most Prolific Authors", fontsize=13, fontweight="bold", color="#f1f5f9")
            ax.grid(True, linestyle="--", alpha=0.4, axis="y")
            for bar, val in zip(bars, author_stats["num_books"]):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                       str(int(val)), ha="center", va="bottom", fontsize=9, color="#94a3b8")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
