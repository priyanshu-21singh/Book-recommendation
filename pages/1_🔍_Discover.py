"""
BookAI — Discover Page (Streamlit 1.36+ compatible)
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
from src.utils.helpers import book_card_html, books_grid_html, section_header, truncate_text

st.set_page_config(
    page_title="Discover — BookAI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()
init_session_state()

with st.sidebar:
    sidebar_logo()
    sidebar_user_panel()
    st.markdown("---")
    n_recs = st.slider("Recommendations", 4, 16, 8, 2)
    st.markdown("---")
    cf_w = st.slider("CF Weight", 0.0, 1.0, 0.6, 0.05)
    cb_w = round(1.0 - cf_w, 2)
    st.caption(f"Content-Based weight: {cb_w}")

@st.cache_resource(show_spinner="Loading recommendation engine …")
def get_engines():
    loader = DataLoader.get_instance()
    cf = CollaborativeFilter(loader.collab_model, loader.book_pivot)
    cbf = ContentBasedFilter(loader.content_model)
    hr = HybridRecommender(cf, cbf, cf_weight=0.6, cb_weight=0.4)
    return loader, cf, cbf, hr

loader, cf, cbf, hr = get_engines()

# ── Page header ───────────────────────────────────────────────────────────────
st.html("""
<div style="padding:30px 0 20px;">
  <div style="color:#a78bfa;font-size:12px;font-weight:700;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;">
    AI Recommendation Engine
  </div>
  <h1 style="font-size:36px;font-weight:900;color:#f1f5f9;letter-spacing:-.5px;margin-bottom:8px;">
    🔍 Discover Books
  </h1>
  <p style="color:#94a3b8;font-size:15px;">
    Pick a book you love and let our AI find your next great read.
  </p>
</div>
""")

# ── Book Selector ─────────────────────────────────────────────────────────────
all_titles = sorted(cf.available_titles)

col_sel, col_mode = st.columns([3, 1])
with col_sel:
    selected = st.selectbox(
        "Choose a book you enjoy:",
        options=[""] + all_titles,
        index=0,
        key="discover_select",
    )
with col_mode:
    mode = st.selectbox(
        "Recommendation Mode",
        ["Hybrid (Best)", "Collaborative", "Content-Based"],
        key="rec_mode",
    )

# Save to history
if selected and selected not in st.session_state.get("history", []):
    st.session_state["history"] = [selected] + st.session_state.get("history", [])[:49]

# ── Selected book info ────────────────────────────────────────────────────────
if selected:
    info = loader.get_book_info(selected)

    c1, c2 = st.columns([1, 4])
    with c1:
        img = info.get("img_url", "")
        if img:
            st.image(img, width=120)
        else:
            st.html('<div style="width:120px;height:160px;background:#1a1a2e;border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:40px;">&#128218;</div>')
    with c2:
        st.html(f"""
<div style="padding:8px 0;">
  <h2 style="color:#f1f5f9;font-size:22px;font-weight:800;margin-bottom:4px;">{info.get('title','')}</h2>
  <p style="color:#94a3b8;font-size:14px;margin-bottom:10px;">by {info.get('author','Unknown')}</p>
  <div style="display:flex;gap:12px;flex-wrap:wrap;">
    <span style="background:rgba(124,58,237,.2);color:#a78bfa;border-radius:20px;padding:4px 12px;font-size:12px;font-weight:600;">
      &#11088; {info.get('avg_rating',0):.1f} / 10
    </span>
    <span style="background:rgba(16,185,129,.15);color:#34d399;border-radius:20px;padding:4px 12px;font-size:12px;font-weight:600;">
      &#128214; {info.get('num_ratings',0):,} ratings
    </span>
    <span style="background:rgba(59,130,246,.15);color:#60a5fa;border-radius:20px;padding:4px 12px;font-size:12px;font-weight:600;">
      &#128197; {info.get('year','N/A')}
    </span>
  </div>
  <p style="color:#64748b;font-size:12px;margin-top:8px;">{info.get('publisher','')}</p>
</div>
""")

    # Bookmark / Rate buttons
    b1, b2, _ = st.columns([1, 1, 5])
    with b1:
        is_bookmarked = selected in st.session_state.get("bookmarks", [])
        label = "✅ Saved" if is_bookmarked else "🔖 Save"
        if st.button(label, key="bm_btn"):
            bm = st.session_state.get("bookmarks", [])
            if selected not in bm:
                bm.insert(0, selected)
            else:
                bm.remove(selected)
            st.session_state["bookmarks"] = bm
            st.rerun()
    with b2:
        current_rating = st.session_state.get("user_ratings", {}).get(selected, 0)
        if st.button(f"{'★' if current_rating else '☆'} Rate", key="rate_toggle"):
            st.session_state["rate_open"] = not st.session_state.get("rate_open", False)

    if st.session_state.get("rate_open"):
        user_rating = st.slider(
            "Your rating (1-10):", 1, 10,
            st.session_state.get("user_ratings", {}).get(selected, 7),
        )
        if st.button("Save Rating", key="save_rating"):
            ur = st.session_state.get("user_ratings", {})
            ur[selected] = user_rating
            st.session_state["user_ratings"] = ur
            st.session_state["rate_open"] = False
            st.success(f"Rated '{truncate_text(selected, 30)}' {user_rating}/10")
            st.rerun()

    st.write("")

    # ── Recommendations ───────────────────────────────────────────────────────
    badge_map = {
        "Hybrid (Best)":  ("🎯 Hybrid", "#7c3aed"),
        "Collaborative":  ("👥 Collaborative", "#3b82f6"),
        "Content-Based":  ("📖 Content-Based", "#10b981"),
    }

    with st.spinner("Generating recommendations …"):
        if mode == "Collaborative":
            recs = cf.recommend(selected, n=n_recs)
        elif mode == "Content-Based":
            recs = cbf.recommend(selected, n=n_recs)
        else:
            recs = hr.recommend(selected, n=n_recs)

    badge_text, badge_color = badge_map[mode]

    if not recs:
        st.warning("No recommendations found for this book.")
    else:
        st.html(section_header(
            f"{badge_text} Recommendations",
            f"Books similar to '{truncate_text(selected, 35)}' using {mode}",
        ))
        cards = []
        for title, score, explanation in recs:
            book_info = loader.get_book_info(title)
            cards.append(book_card_html(
                title=book_info.get("title", title),
                author=book_info.get("author", ""),
                img_url=book_info.get("img_url", ""),
                avg_rating=float(book_info.get("avg_rating", 0)),
                num_ratings=int(book_info.get("num_ratings", 0)),
                badge=badge_text,
                badge_color=badge_color,
                score=score,
                explanation=explanation,
                year=str(book_info.get("year", "")),
            ))
        st.html(books_grid_html(cards, cols=4))

    # ── Compare all 3 methods ─────────────────────────────────────────────────
    with st.expander("🔬 Compare all 3 recommendation methods", expanded=False):
        t1, t2, t3 = st.tabs(["👥 Collaborative", "📖 Content-Based", "🎯 Hybrid"])

        def _render_tab(recs_list, label, color):
            if not recs_list:
                st.warning(f"No {label} results available.")
                return
            for i, (title, score, expl) in enumerate(recs_list[:6], 1):
                inf = loader.get_book_info(title)
                col_a, col_b = st.columns([3, 1])
                with col_a:
                    st.html(f"""
<div style="padding:6px 0;">
  <span style="color:{color};font-weight:700;">#{i}</span>
  <span style="color:#f1f5f9;font-weight:600;margin-left:8px;">{truncate_text(title, 50)}</span><br/>
  <span style="color:#94a3b8;font-size:12px;">{inf.get('author','')} &middot; &#11088; {inf.get('avg_rating',0):.1f}</span><br/>
  <span style="color:#64748b;font-size:11px;">{truncate_text(expl, 60)}</span>
</div>
""")
                with col_b:
                    st.progress(min(float(score), 1.0))
                    st.caption(f"{score:.0%}")

        with t1:
            _render_tab(cf.recommend(selected, n=6), "Collaborative", "#3b82f6")
        with t2:
            _render_tab(cbf.recommend(selected, n=6), "Content-Based", "#10b981")
        with t3:
            _render_tab(hr.recommend(selected, n=6), "Hybrid", "#7c3aed")

else:
    # Empty state
    st.html("""
<div class="empty-state">
  <div class="empty-icon">&#127919;</div>
  <div class="empty-title">Start your discovery</div>
  <div class="empty-sub">Select a book you enjoy from the dropdown above<br/>and our AI will find your next favourite read.</div>
</div>
""")

    if loader.statistics:
        pop = loader.statistics.get("popular")
        if pop is not None and len(pop) > 0:
            st.write("")
            st.html(section_header("💡 Popular picks to get started"))
            cards = []
            for _, row in pop.head(8).iterrows():
                cards.append(book_card_html(
                    title=str(row["title"]),
                    author=str(row.get("author", "")),
                    img_url=str(row.get("img_url", "")),
                    avg_rating=float(row.get("avg_rating", 0)),
                    num_ratings=int(row.get("num_ratings", 0)),
                    badge="⭐ Popular",
                    badge_color="#f59e0b",
                ))
            st.html(books_grid_html(cards, cols=4))
