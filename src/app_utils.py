"""
App Utilities
==============
Shared CSS injection, session-state initialisation, and Streamlit
component helpers used by every page in the multi-page app.

NOTE: Uses st.html() for CSS/HTML injection — required for Streamlit >= 1.36.
st.markdown(unsafe_allow_html=True) no longer renders <style> tags in 1.36+.
"""

from __future__ import annotations

import streamlit as st


# ══════════════════════════════════════════════════════════════════════════════
#  CSS
# ══════════════════════════════════════════════════════════════════════════════

_CSS = """
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap" rel="stylesheet"/>
<style>
/* ── Variables ──────────────────────────────────────────────────────────── */
:root{
  --bg:        #0a0a14;
  --bg2:       #12121f;
  --card:      #181830;
  --card2:     #1f1f3a;
  --accent:    #7c3aed;
  --accent-l:  #a78bfa;
  --blue:      #3b82f6;
  --pink:      #ec4899;
  --green:     #10b981;
  --orange:    #f59e0b;
  --red:       #ef4444;
  --txt:       #f1f5f9;
  --txt2:      #94a3b8;
  --txt3:      #64748b;
  --border:    rgba(124,58,237,.15);
  --border2:   rgba(124,58,237,.45);
  --glow:      rgba(124,58,237,.30);
}

/* ── Reset ──────────────────────────────────────────────────────────────── */
*{box-sizing:border-box;}
html,body,.stApp{
  font-family:'Inter',-apple-system,BlinkMacSystemFont,sans-serif !important;
}

/* ── App background ─────────────────────────────────────────────────────── */
.stApp{
  background:linear-gradient(135deg,#0a0a14 0%,#0d0a1e 45%,#0a1224 100%) !important;
  min-height:100vh;
}

/* ── Hide Streamlit chrome ──────────────────────────────────────────────── */
#MainMenu,footer,header{visibility:hidden !important;}
.stDeployButton{display:none !important;}
[data-testid="stToolbar"]{display:none !important;}
[data-testid="stDecoration"]{display:none !important;}

/* ── Sidebar ────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#0d0d20 0%,#0a0a14 100%) !important;
  border-right:1px solid var(--border) !important;
}
section[data-testid="stSidebar"]>div{background:transparent !important;}

/* ── Sidebar logo ───────────────────────────────────────────────────────── */
.logo-wrap{
  display:flex;align-items:center;gap:10px;
  padding:20px 8px 28px;
}
.logo-icon{font-size:32px;line-height:1;}
.logo-text{
  font-size:22px;font-weight:800;letter-spacing:-.5px;
  background:linear-gradient(90deg,#a78bfa,#ec4899);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
}
.logo-sub{font-size:11px;color:var(--txt3);margin-top:2px;}

/* ── Buttons ────────────────────────────────────────────────────────────── */
.stButton>button{
  background:linear-gradient(135deg,#7c3aed 0%,#6d28d9 100%) !important;
  color:#fff !important;border:none !important;
  border-radius:10px !important;font-weight:600 !important;
  padding:9px 24px !important;font-size:14px !important;
  font-family:'Inter',sans-serif !important;
  transition:all .25s ease !important;
  box-shadow:0 4px 15px rgba(124,58,237,.3) !important;
}
.stButton>button:hover{
  transform:translateY(-2px) !important;
  box-shadow:0 8px 28px rgba(124,58,237,.5) !important;
}

/* ── Inputs / Selects ───────────────────────────────────────────────────── */
.stSelectbox>div>div,
.stMultiSelect>div>div{
  background:var(--card) !important;
  border:1px solid var(--border) !important;
  border-radius:10px !important;
  color:var(--txt) !important;
}
.stTextInput>div>div>input{
  background:var(--card) !important;
  border:1px solid var(--border) !important;
  border-radius:10px !important;color:var(--txt) !important;
  font-family:'Inter',sans-serif !important;
  padding:10px 14px !important;
}
.stTextInput>div>div>input:focus{
  border-color:var(--accent) !important;
  box-shadow:0 0 0 3px var(--glow) !important;
}

/* ── Slider ─────────────────────────────────────────────────────────────── */
[data-baseweb="slider"] [role="slider"]{background:var(--accent) !important;}

/* ── Tabs ───────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"]{
  background:var(--card) !important;
  border-radius:12px !important;padding:5px !important;
  border:1px solid var(--border) !important;
}
.stTabs [data-baseweb="tab"]{
  color:var(--txt2) !important;border-radius:8px !important;
  font-weight:500 !important;font-size:13px !important;
  padding:8px 20px !important;
}
.stTabs [aria-selected="true"]{
  background:var(--accent) !important;color:#fff !important;
}

/* ── Metric cards ───────────────────────────────────────────────────────── */
[data-testid="stMetric"]{
  background:var(--card) !important;
  border:1px solid var(--border) !important;
  border-radius:14px !important;padding:18px 20px !important;
}
[data-testid="stMetricLabel"] p{
  color:var(--txt2) !important;font-size:13px !important;font-weight:500 !important;
}
[data-testid="stMetricValue"]{color:var(--txt) !important;font-weight:700 !important;}
[data-testid="stMetricDelta"]{font-size:12px !important;}

/* ── Expander ───────────────────────────────────────────────────────────── */
.streamlit-expanderHeader{
  background:var(--card) !important;border-radius:10px !important;
  color:var(--txt) !important;font-weight:600 !important;
}
.streamlit-expanderContent{
  background:var(--card2) !important;
  border:1px solid var(--border) !important;border-radius:0 0 10px 10px !important;
}

/* ── Progress ───────────────────────────────────────────────────────────── */
[data-testid="stProgress"]>div>div{
  background:linear-gradient(90deg,#7c3aed,#ec4899) !important;border-radius:99px !important;
}

/* ── Dataframe ──────────────────────────────────────────────────────────── */
.stDataFrame>div{
  background:var(--card) !important;border-radius:12px !important;
  border:1px solid var(--border) !important;
}

/* ── Divider ────────────────────────────────────────────────────────────── */
hr{border:none;border-top:1px solid var(--border) !important;margin:20px 0;}

/* ── Scrollbar ──────────────────────────────────────────────────────────── */
::-webkit-scrollbar{width:6px;height:6px;}
::-webkit-scrollbar-track{background:var(--bg);}
::-webkit-scrollbar-thumb{background:var(--accent);border-radius:3px;}

/* ── Headings ───────────────────────────────────────────────────────────── */
h1,h2,h3,h4,h5,h6{color:var(--txt) !important;}
p{color:var(--txt2);}

/* ══════════════════════════════════════════════════════════════════════════
   BOOK CARDS
   ══════════════════════════════════════════════════════════════════════════ */
.book-grid{
  display:grid;gap:20px;
  grid-template-columns:repeat(auto-fill,minmax(180px,1fr));
  padding:8px 0;
}
.book-card{
  background:linear-gradient(160deg,var(--card) 0%,var(--card2) 100%);
  border:1px solid var(--border);border-radius:16px;
  overflow:hidden;transition:all .3s cubic-bezier(.4,0,.2,1);
  cursor:pointer;position:relative;
}
.book-card:hover{
  transform:translateY(-8px);
  border-color:var(--border2);
  box-shadow:0 20px 50px var(--glow);
}
.card-img-wrap{position:relative;height:220px;overflow:hidden;}
.card-img{width:100%;height:100%;object-fit:cover;transition:transform .4s ease;}
.book-card:hover .card-img{transform:scale(1.05);}
.card-overlay{
  position:absolute;inset:0;
  background:linear-gradient(to top,rgba(10,10,20,.95) 0%,transparent 60%);
}
.card-stars{
  position:absolute;bottom:8px;left:10px;
  font-size:11px;color:var(--orange);letter-spacing:1px;
}
.card-score{
  position:absolute;top:8px;right:8px;
  background:rgba(10,10,20,.85);backdrop-filter:blur(8px);
  border:1px solid var(--accent);border-radius:20px;
  padding:3px 9px;font-size:11px;color:var(--accent-l);font-weight:700;
}
.card-body{padding:12px 12px 14px;}
.card-badge{
  display:inline-block;border-radius:20px;
  padding:2px 10px;font-size:10px;font-weight:700;
  border:1px solid;letter-spacing:.3px;margin-bottom:6px;
}
.card-title{
  color:var(--txt);font-size:13px;font-weight:700;line-height:1.35;
  margin-bottom:4px;
  display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;
  overflow:hidden;
}
.card-author{color:var(--txt2);font-size:11px;margin-bottom:8px;}
.card-meta{display:flex;justify-content:space-between;align-items:center;}
.card-rating{font-size:12px;color:var(--orange);font-weight:600;}
.card-votes{font-size:10px;color:var(--txt3);}
.card-explanation{
  margin-top:8px;font-size:10px;color:var(--txt2);
  border-top:1px solid var(--border);padding-top:6px;
  line-height:1.4;
}

/* ══════════════════════════════════════════════════════════════════════════
   SECTION HEADERS
   ══════════════════════════════════════════════════════════════════════════ */
.section-header{margin:30px 0 18px;}
.section-title{
  font-size:22px;font-weight:800;color:var(--txt);letter-spacing:-.3px;
}
.section-subtitle{color:var(--txt2);font-size:14px;margin-top:4px;}

/* ══════════════════════════════════════════════════════════════════════════
   HERO
   ══════════════════════════════════════════════════════════════════════════ */
.hero{
  text-align:center;padding:60px 20px 50px;
  background:radial-gradient(ellipse 80% 60% at 50% -10%,rgba(124,58,237,.25),transparent);
}
.hero-eyebrow{
  display:inline-block;
  background:rgba(124,58,237,.2);border:1px solid rgba(124,58,237,.4);
  border-radius:20px;padding:5px 16px;font-size:12px;font-weight:600;
  color:var(--accent-l);letter-spacing:1px;text-transform:uppercase;margin-bottom:20px;
}
.hero-title{
  font-size:clamp(36px,5vw,64px);font-weight:900;
  line-height:1.1;letter-spacing:-1.5px;color:var(--txt);margin-bottom:16px;
}
.hero-grad{
  background:linear-gradient(90deg,#a78bfa 0%,#ec4899 50%,#f59e0b 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
}
.hero-sub{
  font-size:18px;color:var(--txt2);max-width:550px;
  margin:0 auto 36px;line-height:1.6;font-weight:400;
}
.hero-stats{
  display:flex;justify-content:center;gap:40px;
  margin-top:20px;flex-wrap:wrap;
}
.stat-item{text-align:center;}
.stat-num{
  font-size:32px;font-weight:900;
  background:linear-gradient(90deg,#a78bfa,#ec4899);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
}
.stat-label{font-size:12px;color:var(--txt3);margin-top:2px;}

/* ══════════════════════════════════════════════════════════════════════════
   FEATURE CARDS
   ══════════════════════════════════════════════════════════════════════════ */
.features-grid{
  display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));
  gap:18px;margin:24px 0;
}
.feature-card{
  background:var(--card);border:1px solid var(--border);
  border-radius:16px;padding:22px 18px;
  transition:all .3s ease;
}
.feature-card:hover{
  border-color:var(--border2);
  box-shadow:0 12px 36px var(--glow);
  transform:translateY(-4px);
}
.feature-icon{font-size:30px;margin-bottom:12px;}
.feature-title{font-size:15px;font-weight:700;color:var(--txt);margin-bottom:6px;}
.feature-desc{font-size:13px;color:var(--txt2);line-height:1.5;}

/* ══════════════════════════════════════════════════════════════════════════
   SEARCH
   ══════════════════════════════════════════════════════════════════════════ */
.search-bar-wrap{
  background:var(--card);border:1px solid var(--border);
  border-radius:14px;padding:20px;margin-bottom:24px;
}

/* ══════════════════════════════════════════════════════════════════════════
   ANALYTICS
   ══════════════════════════════════════════════════════════════════════════ */
.metric-big{
  background:linear-gradient(135deg,var(--card),var(--card2));
  border:1px solid var(--border);border-radius:16px;padding:24px;
  text-align:center;transition:all .3s ease;
}
.metric-big:hover{border-color:var(--border2);box-shadow:0 8px 32px var(--glow);}
.metric-big .val{
  font-size:36px;font-weight:900;letter-spacing:-1px;
}
.metric-big .label{color:var(--txt2);font-size:13px;margin-top:6px;}
.metric-big .sub{color:var(--txt3);font-size:11px;margin-top:2px;}

/* ── Empty state ────────────────────────────────────────────────────────── */
.empty-state{
  text-align:center;padding:60px 20px;
  background:var(--card);border:1px dashed var(--border);border-radius:16px;
}
.empty-icon{font-size:56px;margin-bottom:16px;}
.empty-title{color:var(--txt);font-size:20px;font-weight:700;}
.empty-sub{color:var(--txt2);font-size:14px;margin-top:8px;}

/* ── Pill tags ──────────────────────────────────────────────────────────── */
.pill{
  display:inline-block;border-radius:20px;
  padding:3px 12px;font-size:11px;font-weight:700;
  border:1px solid;margin:2px;
}
</style>
"""


def inject_css() -> None:
    """Inject global CSS — uses st.html() which works in Streamlit 1.36+."""
    # st.html() renders raw HTML directly into the page DOM (not sandboxed)
    # This is the correct API for CSS injection in Streamlit >= 1.36
    st.html(_CSS)


# ══════════════════════════════════════════════════════════════════════════════
#  Session state helpers
# ══════════════════════════════════════════════════════════════════════════════
def init_session_state() -> None:
    """Initialise all session-state keys used across the app."""
    defaults = {
        "bookmarks": [],          # list[str] – book titles
        "user_ratings": {},       # dict[str, int] – title → rating (1-10)
        "history": [],            # list[str] – titles the user has viewed
        "rec_type": "Hybrid",     # str – last selected recommendation type
        "selected_book": None,    # str | None – book selected on Discover page
        "search_query": "",       # str – last search query
        "user_id": 0,             # int – simulated user id
        "rate_open": False,       # bool – rate slider open
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def sidebar_logo() -> None:
    """Render the BookAI sidebar logo."""
    st.html("""
<div class="logo-wrap">
  <div class="logo-icon">&#128218;</div>
  <div>
    <div class="logo-text">BookAI</div>
    <div class="logo-sub">AI-Powered Recommendations</div>
  </div>
</div>
""")


def sidebar_user_panel() -> None:
    """Display a compact user info panel in the sidebar."""
    bookmarks = len(st.session_state.get("bookmarks", []))
    rated = len(st.session_state.get("user_ratings", {}))
    history = len(st.session_state.get("history", []))

    st.html(f"""
<div style="background:rgba(124,58,237,.1);border:1px solid rgba(124,58,237,.2);
            border-radius:12px;padding:14px;margin:8px 0 20px;">
  <div style="color:#a78bfa;font-size:12px;font-weight:700;margin-bottom:10px;">
    &#128100; YOUR ACTIVITY
  </div>
  <div style="display:flex;justify-content:space-between;">
    <div style="text-align:center;">
      <div style="color:#f1f5f9;font-size:16px;font-weight:800;">{bookmarks}</div>
      <div style="color:#64748b;font-size:10px;">Saved</div>
    </div>
    <div style="text-align:center;">
      <div style="color:#f1f5f9;font-size:16px;font-weight:800;">{rated}</div>
      <div style="color:#64748b;font-size:10px;">Rated</div>
    </div>
    <div style="text-align:center;">
      <div style="color:#f1f5f9;font-size:16px;font-weight:800;">{history}</div>
      <div style="color:#64748b;font-size:10px;">Viewed</div>
    </div>
  </div>
</div>
""")
