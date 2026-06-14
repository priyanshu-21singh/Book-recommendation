"""
Utility Helpers
================
Shared formatting, rendering, and display utilities used across
the Streamlit application pages.
"""

from __future__ import annotations

from typing import Optional


# ── Text helpers ─────────────────────────────────────────────────────────────
def truncate_text(text: str, max_len: int = 40, ellipsis: str = "…") -> str:
    """Truncate a string to max_len characters."""
    if not text:
        return ""
    return text if len(text) <= max_len else text[:max_len].rstrip() + ellipsis


def star_rating(rating: float, max_rating: float = 10.0, stars: int = 5) -> str:
    """Convert a numeric rating to a star string."""
    filled = round((rating / max_rating) * stars)
    empty = stars - filled
    return "★" * filled + "☆" * empty


def format_book(info: dict) -> dict:
    """Normalise a book metadata dict for display."""
    return {
        "title": info.get("title", "Unknown Title"),
        "author": info.get("author", "Unknown Author"),
        "year": str(info.get("year", "N/A")),
        "publisher": info.get("publisher", ""),
        "img_url": info.get("img_url", ""),
        "ISBN": info.get("ISBN", ""),
        "avg_rating": float(info.get("avg_rating", 0.0)),
        "num_ratings": int(info.get("num_ratings", 0)),
    }


# ── HTML helpers ─────────────────────────────────────────────────────────────
FALLBACK_IMG = (
    "data:image/svg+xml;charset=UTF-8,"
    "%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='280'%3E"
    "%3Crect width='200' height='280' fill='%231a1a2e'/%3E"
    "%3Ctext x='100' y='130' font-family='Arial' font-size='48' fill='%237c3aed' "
    "text-anchor='middle' dominant-baseline='middle'%3E%F0%9F%93%9A%3C/text%3E"
    "%3Ctext x='100' y='185' font-family='Arial' font-size='12' fill='%2394a3b8' "
    "text-anchor='middle'%3ENo Cover%3C/text%3E"
    "%3C/svg%3E"
)


def book_card_html(
    title: str,
    author: str,
    img_url: str,
    avg_rating: float,
    num_ratings: int,
    badge: str = "",
    badge_color: str = "#7c3aed",
    score: Optional[float] = None,
    explanation: str = "",
    year: str = "",
) -> str:
    """Return a self-contained HTML book card string."""
    short_title = truncate_text(title, 38)
    short_author = truncate_text(author, 28)
    stars = star_rating(avg_rating)
    score_html = f'<div class="card-score">{score:.0%} match</div>' if score else ""
    badge_html = (
        f'<span class="card-badge" style="background:{badge_color}20;color:{badge_color};border-color:{badge_color}40;">'
        f"{badge}</span>"
        if badge else ""
    )
    expl_html = (
        f'<div class="card-explanation" title="{explanation}">'
        f'{truncate_text(explanation, 55)}</div>'
        if explanation else ""
    )

    return f"""
<div class="book-card">
  <div class="card-img-wrap">
    <img
      src="{img_url}"
      onerror="this.onerror=null;this.src='{FALLBACK_IMG}';"
      class="card-img"
      alt="{short_title}"
    />
    <div class="card-overlay"></div>
    {score_html}
    <div class="card-stars">{stars}</div>
  </div>
  <div class="card-body">
    {badge_html}
    <h4 class="card-title" title="{title}">{short_title}</h4>
    <p class="card-author">{short_author}</p>
    <div class="card-meta">
      <span class="card-rating">⭐ {avg_rating:.1f}</span>
      <span class="card-votes">{num_ratings:,} ratings</span>
    </div>
    {expl_html}
  </div>
</div>
"""


def books_grid_html(cards_html: list, cols: int = 4) -> str:
    """Wrap card HTML strings in a responsive grid container."""
    return (
        f'<div class="book-grid" style="grid-template-columns:repeat({cols},1fr);">'
        + "".join(cards_html)
        + "</div>"
    )


def section_header(title: str, subtitle: str = "") -> str:
    """Return styled section header HTML."""
    sub = f'<p class="section-subtitle">{subtitle}</p>' if subtitle else ""
    return f"""
<div class="section-header">
  <h2 class="section-title">{title}</h2>
  {sub}
</div>
"""


def badge(text: str, color: str = "#7c3aed") -> str:
    return (
        f'<span style="background:{color}22;color:{color};border:1px solid {color}44;'
        f'border-radius:20px;padding:3px 12px;font-size:12px;font-weight:600;">'
        f"{text}</span>"
    )
