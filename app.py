"""
BookAI — Home Page (Streamlit 1.36+ compatible)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from src.app_utils import inject_css, init_session_state, sidebar_logo, sidebar_user_panel
from src.data.loader import DataLoader
from src.utils.helpers import book_card_html, books_grid_html, section_header

st.set_page_config(
    page_title="BookAI — Discover Your Next Read",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()
init_session_state()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    sidebar_logo()
    sidebar_user_panel()
    st.markdown("---")
    st.caption("Navigate using the pages above ↑")

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading BookAI …")
def get_loader() -> DataLoader:
    return DataLoader.get_instance()

loader = get_loader()
stats_data = loader.statistics
stats = stats_data["stats"] if stats_data else {}

# ══════════════════════════════════════════════════════════════════════════════
#  HERO
# ══════════════════════════════════════════════════════════════════════════════
total_books = f"{stats.get('total_books', 160_000):,}"
total_users = f"{stats.get('total_users', 270_000):,}"
total_ratings = f"{stats.get('total_ratings', 1_000_000):,}"

st.html(f"""
<div class="hero">
  <div class="hero-eyebrow">&#10024; AI-Powered Book Discovery</div>
  <h1 class="hero-title">
    Find Books You'll<br/><span class="hero-grad">Absolutely Love</span>
  </h1>
  <p class="hero-sub">
    Powered by hybrid machine learning &mdash; combining collaborative filtering
    and content-based AI to surface your next perfect read.
  </p>
  <div class="hero-stats">
    <div class="stat-item">
      <div class="stat-num">{total_books}</div>
      <div class="stat-label">Books Indexed</div>
    </div>
    <div class="stat-item">
      <div class="stat-num">{total_ratings}</div>
      <div class="stat-label">Ratings Analysed</div>
    </div>
    <div class="stat-item">
      <div class="stat-num">{total_users}</div>
      <div class="stat-label">Readers Profiled</div>
    </div>
    <div class="stat-item">
      <div class="stat-num">3</div>
      <div class="stat-label">AI Models</div>
    </div>
  </div>
</div>
""")

# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE HIGHLIGHTS
# ══════════════════════════════════════════════════════════════════════════════
st.html("""
<div class="features-grid">
  <div class="feature-card">
    <div class="feature-icon">&#129309;</div>
    <div class="feature-title">Collaborative Filtering</div>
    <div class="feature-desc">
      KNN with cosine similarity finds readers just like you and surfaces
      what they loved &mdash; even if you've never heard of those books.
    </div>
  </div>
  <div class="feature-card">
    <div class="feature-icon">&#128218;</div>
    <div class="feature-title">Content-Based AI</div>
    <div class="feature-desc">
      TF-IDF analysis of titles, authors, and publishers calculates deep
      semantic similarity to find books that match your taste.
    </div>
  </div>
  <div class="feature-card">
    <div class="feature-icon">&#127919;</div>
    <div class="feature-title">Hybrid Recommendations</div>
    <div class="feature-desc">
      A weighted blend (60% CF + 40% CB) gives you the best of both worlds &mdash;
      personalised yet diverse recommendations.
    </div>
  </div>
  <div class="feature-card">
    <div class="feature-icon">&#128161;</div>
    <div class="feature-title">Explainable AI</div>
    <div class="feature-desc">
      Every recommendation comes with a human-readable reason so you always
      know <em>why</em> a book was suggested.
    </div>
  </div>
  <div class="feature-card">
    <div class="feature-icon">&#128202;</div>
    <div class="feature-title">Evaluation Dashboard</div>
    <div class="feature-desc">
      Live Precision@K, Recall@K, NDCG@K, RMSE, and MAE metrics let you
      inspect model quality at any depth.
    </div>
  </div>
  <div class="feature-card">
    <div class="feature-icon">&#128218;</div>
    <div class="feature-title">Personal Bookshelf</div>
    <div class="feature-desc">
      Save favourites, rate books, and watch your personalised feed evolve
      with every interaction.
    </div>
  </div>
</div>
""")

# ══════════════════════════════════════════════════════════════════════════════
#  TRENDING BOOKS
# ══════════════════════════════════════════════════════════════════════════════
if stats_data and len(stats_data.get("trending", [])) > 0:
    trending_df = stats_data["trending"].head(8)
    st.html(section_header("🔥 Trending Right Now", "Top-rated titles with the highest community scores"))
    cards = []
    for _, row in trending_df.iterrows():
        cards.append(book_card_html(
            title=str(row["title"]),
            author=str(row.get("author", "")),
            img_url=str(row.get("img_url", "")),
            avg_rating=float(row.get("avg_rating", 0)),
            num_ratings=int(row.get("num_ratings", 0)),
            badge="🔥 Trending",
            badge_color="#ec4899",
            year=str(row.get("year", "")),
        ))
    st.html(books_grid_html(cards, cols=4))

st.write("")

# ══════════════════════════════════════════════════════════════════════════════
#  POPULAR BOOKS
# ══════════════════════════════════════════════════════════════════════════════
if stats_data and len(stats_data.get("popular", [])) > 0:
    popular_df = stats_data["popular"].head(8)
    st.html(section_header("⭐ Most Popular", "The books our community can't stop reading"))
    cards = []
    for _, row in popular_df.iterrows():
        cards.append(book_card_html(
            title=str(row["title"]),
            author=str(row.get("author", "")),
            img_url=str(row.get("img_url", "")),
            avg_rating=float(row.get("avg_rating", 0)),
            num_ratings=int(row.get("num_ratings", 0)),
            badge="⭐ Popular",
            badge_color="#f59e0b",
            year=str(row.get("year", "")),
        ))
    st.html(books_grid_html(cards, cols=4))

st.write("")
st.write("")

# ── Footer ────────────────────────────────────────────────────────────────────
st.html("""
<div style="text-align:center;padding:40px 0 20px;border-top:1px solid rgba(124,58,237,.15);margin-top:20px;">
  <div style="font-size:24px;margin-bottom:10px;">&#128218;</div>
  <div style="color:#64748b;font-size:13px;">
    BookAI &middot; Built with Streamlit, scikit-learn, and the BX-CrossRef dataset
  </div>
  <div style="color:#475569;font-size:11px;margin-top:6px;">
    Hybrid Recommendation System &middot; Portfolio Project
  </div>
</div>
""")
