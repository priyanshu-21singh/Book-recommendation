# 📚 BookAI — Hybrid Book Recommendation System

> A production-quality, portfolio-level AI/ML project combining Collaborative Filtering, Content-Based Filtering, and a Hybrid model — built with Streamlit, scikit-learn, and the BX-CrossRef dataset.

---

## 🌟 Features

| Feature | Description |
|---|---|
| 🤝 **Collaborative Filtering** | KNN with cosine similarity on a 742-book user-item matrix |
| 📖 **Content-Based Filtering** | TF-IDF (8 000 features) + cosine similarity on title, author, publisher |
| 🎯 **Hybrid Recommendations** | Weighted blend: 60% CF + 40% CB |
| 💡 **Explainable AI** | Every recommendation shows *why* it was suggested |
| 🔥 **Trending & Popular** | Data-driven popularity and trending scores |
| 🔎 **Full-Text Search** | Searches across 160 000+ books with filters and sorting |
| 📚 **Personal Bookshelf** | Save bookmarks, rate books (1–10), track history |
| 🎯 **Personalised Feed** | Recommendations powered by your ratings and bookmarks |
| 📊 **Evaluation Dashboard** | Precision@K, Recall@K, F1@K, NDCG@K, RMSE, MAE |
| 🎨 **Premium Dark UI** | Netflix/Spotify-inspired design with smooth animations |

---

## 🏗️ Architecture

```
Book recommendation/
├── app.py                          ← Home page (hero, trending, popular)
├── train.py                        ← Model training pipeline (run once)
├── pages/
│   ├── 1_🔍_Discover.py            ← AI recommendation engine
│   ├── 2_🔎_Search.py              ← Full-text search
│   ├── 3_📚_My_Shelf.py            ← Bookmarks, ratings, personalization
│   └── 4_📊_Analytics.py           ← Model evaluation dashboard
├── src/
│   ├── app_utils.py                ← Shared CSS, session state, sidebar
│   ├── data/
│   │   └── loader.py               ← DataLoader singleton with caching
│   ├── models/
│   │   ├── collaborative.py        ← KNN CollaborativeFilter class
│   │   ├── content_based.py        ← TF-IDF ContentBasedFilter class
│   │   └── hybrid.py               ← HybridRecommender class
│   ├── evaluation/
│   │   └── metrics.py              ← RecommenderEvaluator class
│   └── utils/
│       └── helpers.py              ← Book card HTML, formatting utilities
├── artifacts/                      ← Pre-trained + generated model files
│   ├── book_pivot.pkl              ← 742 books × 888 users matrix
│   ├── final_ratings.pkl           ← 487 671 ratings with metadata
│   ├── books_model.pkl             ← Index of 742 CF-eligible titles
│   ├── collab_model.pkl            ← [Generated] KNN cosine model
│   ├── content_model.pkl           ← [Generated] TF-IDF + similarity matrix
│   ├── statistics.pkl              ← [Generated] Popular/trending tables
│   └── evaluation_metrics.pkl      ← [Generated] Precision@K, RMSE, etc.
├── Data/
│   ├── BX-Books.csv                ← Raw book metadata (77 MB)
│   ├── BX-Book-Ratings.csv         ← Raw ratings (30 MB)
│   └── BX-Users.csv                ← Raw user data (12 MB)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Activate the virtual environment

```powershell
.\env\Scripts\Activate.ps1
```

### 2. Install dependencies (if not already done)

```powershell
pip install -r requirements.txt
```

### 3. Train the models (run once — takes ~2 minutes)

```powershell
python train.py
```

This generates 4 new artifacts in `artifacts/`:
- `collab_model.pkl` — KNN collaborative filter
- `content_model.pkl` — TF-IDF content-based model
- `statistics.pkl` — Popular/trending data
- `evaluation_metrics.pkl` — Precision@K, Recall@K, NDCG@K, RMSE, MAE

### 4. Launch the app

```powershell
streamlit run app.py
```

The app opens at **http://localhost:8501** 🎉

---

## 🤖 Algorithms

### Collaborative Filtering (Item-Item KNN)
- **Data**: 742 books × 888 users rating matrix (BX-CrossRef filtered to power users)
- **Algorithm**: `sklearn.NearestNeighbors` with `metric='cosine'`, `algorithm='brute'`
- **Why cosine?**: Sparse matrices benefit from direction-based similarity over magnitude-based (Euclidean/Minkowski)
- **Inference**: Given book B, find its K nearest neighbours in the rating vector space

### Content-Based Filtering (TF-IDF)
- **Data**: 742 books (same as CF) with title, author, publisher text
- **Algorithm**: TF-IDF vectorizer (8 000 features, bigrams, sublinear TF) → cosine similarity matrix (742×742)
- **Author weighting**: Author tokens are repeated 3× to give author similarity more weight
- **Inference**: Given book B, return the top-K books by cosine similarity score

### Hybrid Recommender
- **Formula**: `hybrid_score = 0.6 × CF_score + 0.4 × CB_score`
- **Normalisation**: Each system's scores are min-max normalised before blending
- **Fallback**: If one system has no results, the other system is used alone
- **Personalisation**: Averages feature vectors of liked books → finds nearest neighbours

### Popularity & Trending
- **Popular score**: `0.55 × (num_ratings / max_ratings) + 0.45 × (avg_rating / 10)`
- **Trending score**: `0.65 × (avg_rating / 10) + 0.35 × (num_ratings / max_ratings)` (post-1995 only)

---

## 📊 Evaluation Metrics

| Metric | How It's Computed |
|---|---|
| **Precision@K** | % of top-K recommendations that are "relevant" |
| **Recall@K** | % of all relevant books that appear in top-K |
| **F1@K** | Harmonic mean of Precision@K and Recall@K |
| **NDCG@K** | Normalised Discounted Cumulative Gain — ranks relevant items higher |
| **RMSE** | Root Mean Squared Error of mean-book-rating baseline prediction |
| **MAE** | Mean Absolute Error of mean-book-rating baseline prediction |
| **Coverage** | % of the catalogue the engine can recommend from |

**Relevance definition**: A recommended book is considered relevant if it shares readers who gave the seed book ≥7/10 ratings — approximating real user satisfaction.

---

## 🎨 UI Design

- **Theme**: Dark mode inspired by Netflix and Spotify
- **Colors**: Deep navy (`#0a0a14`) background · Purple (`#7c3aed`) accent · Pink (`#ec4899`) gradient
- **Typography**: Inter (Google Fonts) — 300 to 900 weight
- **Cards**: Glassmorphism-style with purple glow on hover, animated transform
- **Animations**: CSS `transition: all 0.3s cubic-bezier` on cards; fade-in on load
- **Responsive**: CSS Grid with `auto-fill` and `minmax` for fluid card layouts

---

## 📈 Data Flow

```
BX-CrossRef CSV Files
        ↓
  Data Preprocessing
  (HTML decode, URL fix, year parse)
        ↓
    book_pivot.pkl          final_ratings.pkl
   (742 × 888 matrix)      (487 671 rows)
        ↓                         ↓
  CollaborativeFilter      ContentBasedFilter
  (KNN cosine, k=12)       (TF-IDF + cosine sim)
        ↓                         ↓
           HybridRecommender
           (0.6 CF + 0.4 CB)
                 ↓
         Streamlit App
    (5 pages, session state)
```

---

## 🔮 Future Improvements

1. **Matrix Factorization** — SVD/ALS for better latent factor modelling
2. **Deep Learning** — Neural Collaborative Filtering (NCF) for non-linear patterns
3. **Genre Tags** — Add genre metadata for richer content features
4. **User Authentication** — Persist bookmarks/ratings across sessions (database)
5. **Real-time Retraining** — Incremental model updates as users rate books
6. **A/B Testing** — Compare recommendation strategies with live metrics
7. **Book Summaries** — Integrate Google Books API for plot descriptions
8. **Deployment** — Streamlit Cloud / Docker / AWS ECS

---

## 📦 Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit 1.58 + Custom CSS |
| ML | scikit-learn 1.9 (KNN, TF-IDF) |
| Data | pandas 3.0, numpy 2.4, scipy 1.17 |
| Visualization | matplotlib 3.11, seaborn 0.13 |
| Data Format | Pickle (.pkl) for serialized models |
| Dataset | BX-CrossRef (Book-Crossing) — 271 379 users, 278 858 books |

---

*Built as a portfolio-quality ML/AI project showcasing hybrid recommendation systems.*
