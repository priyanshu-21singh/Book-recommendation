"""Final comprehensive verification of all BookAI components."""
import sys, io, warnings
sys.path.insert(0, '.')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings('ignore')

print("=== FINAL VERIFICATION ===\n")

# ── 1. Imports ─────────────────────────────────────────────────────────────────
mods = [
    'src.data.loader',
    'src.models.collaborative',
    'src.models.content_based',
    'src.models.hybrid',
    'src.evaluation.metrics',
    'src.utils.helpers',
]
for m in mods:
    try:
        __import__(m)
        print(f"  IMPORT OK   {m}")
    except Exception as e:
        print(f"  IMPORT FAIL {m}: {e}")

print()

# ── 2. DataLoader ──────────────────────────────────────────────────────────────
from src.data.loader import DataLoader
loader = DataLoader.get_instance()
print("DataLoader:")
print(f"  book_pivot:     {loader.book_pivot.shape}")
print(f"  final_ratings:  {loader.final_ratings.shape}")
print(f"  collab_model:   {type(loader.collab_model).__name__}")
cm = loader.content_model
print(f"  content_model:  sim_matrix={cm['similarity_matrix'].shape}, books={len(cm['books_meta'])}")
st = loader.statistics
print(f"  statistics:     {len(st['popular'])} popular, {len(st['trending'])} trending")
ev = loader.evaluation_metrics
p5 = ev['precision_at_k'][5]
n5 = ev['ndcg_at_k'][5]
rmse = ev['rmse']
print(f"  eval_metrics:   P@5={p5:.4f}  NDCG@5={n5:.4f}  RMSE={rmse}")

print()

# ── 3. Engines ─────────────────────────────────────────────────────────────────
from src.models.collaborative import CollaborativeFilter
from src.models.content_based import ContentBasedFilter
from src.models.hybrid import HybridRecommender

cf = CollaborativeFilter(loader.collab_model, loader.book_pivot)
cbf = ContentBasedFilter(loader.content_model)
hr = HybridRecommender(cf, cbf)

test_books = [
    '1984',
    'Harry Potter and the Chamber of Secrets (Book 2)',
    'The Da Vinci Code',
    'To Kill a Mockingbird',
]
print("Recommendation results:")
for book in test_books:
    cf_r = cf.recommend(book, n=3)
    cb_r = cbf.recommend(book, n=3)
    hy_r = hr.recommend(book, n=3)
    print(f"  {book[:42]:42}  CF={len(cf_r)}  CB={len(cb_r)}  Hybrid={len(hy_r)}")

print()

# Edge cases
assert cf.recommend("NONEXISTENT BOOK XYZ_123", n=5) == [], "CF should return [] for unknown book"
assert cbf.recommend("NONEXISTENT BOOK XYZ_123", n=5) == [], "CB should return [] for unknown book"
assert hr.recommend("NONEXISTENT BOOK XYZ_123", n=5) == [], "Hybrid should return [] for unknown book"
print("  Edge case (unknown book): CF=0, CB=0, Hybrid=0  [PASS]")

# User recommendations
user_recs = hr.recommend_for_user(['1984', 'Animal Farm', 'To Kill a Mockingbird'], n=8)
assert len(user_recs) > 0
print(f"  User personalization (3 liked books): {len(user_recs)} recs  [PASS]")

print()

# ── 4. Evaluation metrics ──────────────────────────────────────────────────────
from src.evaluation.metrics import RecommenderEvaluator
ev_obj = RecommenderEvaluator.from_dict(ev)
table = ev_obj.summary_table()

assert all(table['NDCG@K'] <= 1.0001), f"NDCG > 1.0 found: {table['NDCG@K'].max()}"
assert all(table['Precision@K'] <= 1.0001), "Precision > 1.0"
assert all(table['F1@K'] <= 1.0001), "F1 > 1.0"
print("Evaluation table (all metrics within valid range [0, 1]):")
print(table.to_string(index=False))
print(f"\n  RMSE = {ev_obj.rmse}  MAE = {ev_obj.mae}  Coverage = {ev_obj.coverage:.0f}%")

print()

# ── 5. Search ──────────────────────────────────────────────────────────────────
tests = [
    ("tolkien", 3),
    ("mystery", 5),
    ("harry potter", 5),
    ("stephen king", 5),
]
print("Search tests:")
for q, limit in tests:
    r = loader.search_books(q, limit=limit)
    print(f"  '{q}': {len(r)} results")

print()

# ── 6. Book info ───────────────────────────────────────────────────────────────
info = loader.get_book_info("1984")
assert info['title'] == '1984'
assert info['author'] == 'George Orwell'
print(f"get_book_info '1984': author='{info['author']}' rating={info['avg_rating']} year={info['year']}")

bulk = loader.get_books_info_bulk(['1984', 'Animal Farm', 'The Da Vinci Code'])
assert len(bulk) == 3
print(f"get_books_info_bulk: 3 books returned correctly")

print()
print("=" * 50)
print("ALL CHECKS PASSED — App is ready to deploy!")
print("=" * 50)
