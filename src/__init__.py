"""Book Recommendation System package."""
from src.data.loader import DataLoader
from src.models.collaborative import CollaborativeFilter
from src.models.content_based import ContentBasedFilter
from src.models.hybrid import HybridRecommender

__all__ = ["DataLoader", "CollaborativeFilter", "ContentBasedFilter", "HybridRecommender"]
__version__ = "1.0.0"
