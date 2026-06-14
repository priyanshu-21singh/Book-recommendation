"""
BookAI — My Shelf Page (Streamlit 1.36+ compatible)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from src.app_utils import inject_css, init_session_state, sidebar_logo, sidebar_user_panel
from src.data.loader import DataLoader
from src.models.collaborative import CollaborativeFilter
from src.models.content_based import ContentBasedFilter
from src.models.hybrid import HybridRecommender
from src.utils.helpers import book_card_html, books_grid_html, section_header, truncate_text, star_rating

st.set_page_config(
    page_title="My Shelf — BookAI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()
init_session_state()

with st.sidebar:
    sidebar_logo()
    sidebar_user_panel()
    st.markdown("---")
    if st.button("🗑 Clear Bookmarks"):
        st.session_state["bookmarks"] = []
        st.rerun()
    if st.button("🗑 Clear Ratings"):
        st.session_state["user_ratings"] = {}
        st.rerun()
    if st.button("🗑 Clear History"):
        st.session_state["history"] = []
        st.rerun()

@st.cache_resource(show_spinner=False)
def get_engines():
    loader = DataLoader.get_instance()
    cf = CollaborativeFilter(loader.collab_model, loader.book_pivot)
    cbf = ContentBasedFilter(loader.content_model)
    hr = HybridRecommender(cf, cbf)
    return loader, cf, cbf, hr

loader, cf, cbf, hr = get_engines()

st.html("""
<div style="padding:30px 0 20px;">
  <div style="color:#a78bfa;font-size:12px;font-weight:700;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;">
    Personal Library
  </div>
  <h1 style="font-size:36px;font-weight:900;color:#f1f5f9;letter-spacing:-.5px;margin-bottom:8px;">
    📚 My Shelf
  </h1>
  <p style="color:#94a3b8;font-size:15px;">
    Your saved books, ratings, and personalised recommendations.
  </p>
</div>
""")

tab_bm, tab_rate, tab_hist, tab_personal = st.tabs(
    ["🔖 Bookmarks", "⭐ My Ratings", "🕐 History", "🎯 For You"]
)

# ── BOOKMARKS ─────────────────────────────────────────────────────────────────
with tab_bm:
    bookmarks = st.session_state.get("bookmarks", [])
    if not bookmarks:
        st.html("""
<div class="empty-state">
  <div class="empty-icon">&#128278;</div>
  <div class="empty-title">No bookmarks yet</div>
  <div class="empty-sub">Head to Discover and click <strong>Save</strong> on any book.</div>
</div>
""")
    else:
        st.html(section_header(f"🔖 Saved Books ({len(bookmarks)})", "Books you've saved for later"))
        cards = []
        for title in bookmarks:
            info = loader.get_book_info(title)
            cards.append(book_card_html(
                title=info.get("title", title),
                author=info.get("author", ""),
                img_url=info.get("img_url", ""),
                avg_rating=float(info.get("avg_rating", 0)),
                num_ratings=int(info.get("num_ratings", 0)),
                badge="🔖 Saved",
                badge_color="#7c3aed",
                year=str(info.get("year", "")),
            ))
        st.html(books_grid_html(cards, cols=4))

        st.write("")
        remove_book = st.selectbox("Remove a bookmark:", options=[""] + bookmarks, key="remove_bm")
        if remove_book:
            if st.button(f"Remove '{truncate_text(remove_book, 30)}'", key="do_remove"):
                bm = st.session_state["bookmarks"]
                bm.remove(remove_book)
                st.session_state["bookmarks"] = bm
                st.rerun()

# ── RATINGS ───────────────────────────────────────────────────────────────────
with tab_rate:
    user_ratings = st.session_state.get("user_ratings", {})

    st.html(section_header("⭐ Rate a Book", "Your ratings power personalized recommendations"))
    all_titles = sorted(cf.available_titles)
    rate_book = st.selectbox("Choose a book to rate:", options=[""] + all_titles, key="rate_book_sel")
    if rate_book:
        current = user_ratings.get(rate_book, 5)
        new_rating = st.slider("Rating (1-10):", 1, 10, current, key="rate_slider")
        if st.button("Save Rating", key="save_new_rating"):
            user_ratings[rate_book] = new_rating
            st.session_state["user_ratings"] = user_ratings
            st.success(f"Saved: {new_rating}/10 for '{truncate_text(rate_book, 30)}'")
            st.rerun()

    st.markdown("---")

    if not user_ratings:
        st.html("""
<div class="empty-state">
  <div class="empty-icon">&#11088;</div>
  <div class="empty-title">No ratings yet</div>
  <div class="empty-sub">Rate books to unlock personalised recommendations.</div>
</div>
""")
    else:
        st.html(section_header(f"Your Ratings ({len(user_ratings)})"))
        for book_t, rating in sorted(user_ratings.items(), key=lambda x: x[1], reverse=True):
            info = loader.get_book_info(book_t)
            cl, cr = st.columns([1, 6])
            with cl:
                img = info.get("img_url", "")
                if img:
                    st.image(img, width=55)
            with cr:
                stars = star_rating(rating)
                st.html(f"""
<div style="border-bottom:1px solid rgba(124,58,237,.1);padding-bottom:10px;margin-bottom:10px;">
  <div style="color:#f1f5f9;font-size:14px;font-weight:700;">{truncate_text(book_t, 55)}</div>
  <div style="color:#94a3b8;font-size:12px;">{info.get('author','')}</div>
  <div style="color:#f59e0b;font-size:14px;margin-top:4px;">{stars} {rating}/10</div>
</div>
""")

# ── HISTORY ───────────────────────────────────────────────────────────────────
with tab_hist:
    history = st.session_state.get("history", [])
    if not history:
        st.html("""
<div class="empty-state">
  <div class="empty-icon">&#128336;</div>
  <div class="empty-title">No history yet</div>
  <div class="empty-sub">Books you browse on the Discover page appear here.</div>
</div>
""")
    else:
        st.html(section_header(f"Recently Viewed ({len(history)})"))
        cards = []
        for title in history[:16]:
            info = loader.get_book_info(title)
            cards.append(book_card_html(
                title=info.get("title", title),
                author=info.get("author", ""),
                img_url=info.get("img_url", ""),
                avg_rating=float(info.get("avg_rating", 0)),
                num_ratings=int(info.get("num_ratings", 0)),
                badge="🕐 Viewed",
                badge_color="#6b7280",
            ))
        st.html(books_grid_html(cards, cols=4))

# ── PERSONALIZED ──────────────────────────────────────────────────────────────
with tab_personal:
    bookmarks = st.session_state.get("bookmarks", [])
    user_ratings_data = st.session_state.get("user_ratings", {})

    liked = list(bookmarks)
    for t, r in user_ratings_data.items():
        if r >= 7 and t not in liked:
            liked.append(t)

    if not liked:
        st.html("""
<div class="empty-state">
  <div class="empty-icon">&#127919;</div>
  <div class="empty-title">No personalized data yet</div>
  <div class="empty-sub">Save bookmarks or rate books 7+ to unlock your personalized feed.</div>
</div>
""")
    else:
        st.html(section_header(
            "🎯 Recommended Just For You",
            f"Based on {len(liked)} book{'s' if len(liked)!=1 else ''} you love",
        ))

        with st.spinner("Personalizing your recommendations …"):
            personal_recs = hr.recommend_for_user(liked, n=12)

        if not personal_recs:
            st.warning("Not enough overlapping data. Try saving more books from the Discover catalogue.")
        else:
            cards = []
            for title, score, explanation in personal_recs:
                info = loader.get_book_info(title)
                cards.append(book_card_html(
                    title=info.get("title", title),
                    author=info.get("author", ""),
                    img_url=info.get("img_url", ""),
                    avg_rating=float(info.get("avg_rating", 0)),
                    num_ratings=int(info.get("num_ratings", 0)),
                    badge="🎯 For You",
                    badge_color="#7c3aed",
                    score=score,
                    explanation=explanation,
                ))
            st.html(books_grid_html(cards, cols=4))

            st.write("")
            with st.expander("Based on your liked books"):
                for t in liked[:10]:
                    info = loader.get_book_info(t)
                    st.write(f"• **{truncate_text(t, 50)}** — {info.get('author','')}")
