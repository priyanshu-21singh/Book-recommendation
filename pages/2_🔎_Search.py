"""
BookAI — Search Page (Streamlit 1.36+ compatible)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from src.app_utils import inject_css, init_session_state, sidebar_logo, sidebar_user_panel
from src.data.loader import DataLoader
from src.utils.helpers import book_card_html, books_grid_html, section_header, truncate_text

st.set_page_config(
    page_title="Search — BookAI",
    page_icon="🔎",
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

# ── Page header ───────────────────────────────────────────────────────────────
st.html("""
<div style="padding:30px 0 20px;">
  <div style="color:#a78bfa;font-size:12px;font-weight:700;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;">
    Book Library
  </div>
  <h1 style="font-size:36px;font-weight:900;color:#f1f5f9;letter-spacing:-.5px;margin-bottom:8px;">
    🔎 Search Books
  </h1>
  <p style="color:#94a3b8;font-size:15px;">
    Search across 160,000+ books by title or author.
  </p>
</div>
""")

# ── Search Bar & Filters ──────────────────────────────────────────────────────
query = st.text_input(
    "Search by title or author:",
    value=st.session_state.get("search_query", ""),
    placeholder="e.g. Harry Potter, Stephen King, Da Vinci …",
    key="search_input",
)
st.session_state["search_query"] = query

c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
with c1:
    year_range = st.slider("Publication year", 1900, 2005, (1990, 2005))
with c2:
    sort_by = st.selectbox(
        "Sort by",
        ["popularity", "rating", "year", "title"],
        format_func=lambda x: {
            "popularity": "Most Popular",
            "rating": "Highest Rated",
            "year": "Newest First",
            "title": "Title A-Z",
        }[x],
    )
with c3:
    min_rating = st.slider("Min rating", 0.0, 10.0, 0.0, 0.5)
with c4:
    limit = st.selectbox("Show", [20, 40, 60, 100], index=1)

# ── Results ───────────────────────────────────────────────────────────────────
if query.strip():
    with st.spinner("Searching …"):
        results = loader.search_books(
            query=query,
            min_rating=min_rating,
            year_min=year_range[0],
            year_max=year_range[1],
            sort_by=sort_by,
            limit=limit,
        )

    if results.empty:
        st.html("""
<div class="empty-state">
  <div class="empty-icon">&#128269;</div>
  <div class="empty-title">No results found</div>
  <div class="empty-sub">Try different keywords or broaden your filters.</div>
</div>
""")
    else:
        count = len(results)
        st.html(section_header(
            f"📚 {count} result{'s' if count != 1 else ''} for '{query}'",
            f"Sorted by {sort_by} · Min rating {min_rating}",
        ))

        view = st.radio("View:", ["Grid", "List"], horizontal=True, key="search_view")

        if view == "Grid":
            cards = []
            for _, row in results.iterrows():
                yr = str(int(row["year"])) if str(row.get("year", "")).replace(".0", "").isdigit() else ""
                cards.append(book_card_html(
                    title=str(row["title"]),
                    author=str(row.get("author", "")),
                    img_url=str(row.get("img_url", "")),
                    avg_rating=float(row.get("avg_rating", 0)),
                    num_ratings=int(row.get("num_ratings", 0)),
                    badge="🔎 Search",
                    badge_color="#3b82f6",
                    year=yr,
                ))
            st.html(books_grid_html(cards, cols=4))
        else:
            for _, row in results.iterrows():
                title = str(row["title"])
                author = str(row.get("author", "Unknown"))
                rating = float(row.get("avg_rating", 0))
                n_rat = int(row.get("num_ratings", 0))
                yr_raw = str(row.get("year", ""))
                year = str(int(float(yr_raw))) if yr_raw.replace(".0", "").isdigit() else "N/A"
                img = str(row.get("img_url", ""))

                c_img, c_txt = st.columns([1, 8])
                with c_img:
                    if img:
                        st.image(img, width=60)
                    else:
                        st.html('<div style="width:60px;height:80px;background:#1a1a2e;border-radius:6px;display:flex;align-items:center;justify-content:center;font-size:24px;">&#128218;</div>')
                with c_txt:
                    st.html(f"""
<div style="padding:4px 0 8px;border-bottom:1px solid rgba(124,58,237,.1);">
  <span style="color:#f1f5f9;font-weight:700;font-size:15px;">{truncate_text(title, 70)}</span>
  <span style="color:#94a3b8;font-size:13px;"> &middot; by {truncate_text(author, 30)}</span><br/>
  <span style="color:#f59e0b;font-size:12px;">&#11088; {rating:.1f}</span>
  <span style="color:#64748b;font-size:12px;margin-left:12px;">&#128214; {n_rat:,} ratings</span>
  <span style="color:#64748b;font-size:12px;margin-left:12px;">&#128197; {year}</span>
</div>
""")

else:
    st.html("""
<div class="empty-state">
  <div class="empty-icon">&#128269;</div>
  <div class="empty-title">Search the Library</div>
  <div class="empty-sub">Type a book title, author name, or keyword above to get started.</div>
</div>
""")

    if loader.statistics:
        all_books = loader.statistics.get("all_books")
        if all_books is not None and len(all_books) > 0:
            st.write("")
            st.html(section_header("📖 Browse Popular Books", "Top books by community ratings"))
            top = all_books.sort_values("num_ratings", ascending=False).head(8)
            cards = []
            for _, row in top.iterrows():
                cards.append(book_card_html(
                    title=str(row["title"]),
                    author=str(row.get("author", "")),
                    img_url=str(row.get("img_url", "")),
                    avg_rating=float(row.get("avg_rating", 0)),
                    num_ratings=int(row.get("num_ratings", 0)),
                    badge="📚 Library",
                    badge_color="#3b82f6",
                ))
            st.html(books_grid_html(cards, cols=4))
