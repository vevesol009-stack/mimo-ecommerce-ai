import pytest
from models.recommender import RecommendationEngine
from models.sentiment import SentimentAnalyzer
from models.ab_testing import ABTestManager


class TestRecommendationEngine:
    def setup_method(self):
        self.engine = RecommendationEngine()

    def test_track_and_recommend(self):
        # Track interactions
        self.engine.track_interaction("user1", "item1", "purchase")
        self.engine.track_interaction("user1", "item2", "view")
        self.engine.track_interaction("user2", "item1", "purchase")
        self.engine.track_interaction("user2", "item3", "purchase")
        self.engine.track_interaction("user3", "item2", "click")
        self.engine.track_interaction("user3", "item4", "purchase")

        recs = self.engine.get_recommendations("user1", n_recommendations=3)
        assert isinstance(recs, list)
        assert len(recs) <= 3

    def test_popular_items_fallback(self):
        self.engine.track_interaction("user1", "item1", "purchase")
        self.engine.track_interaction("user2", "item1", "view")
        recs = self.engine.get_recommendations("unknown_user", n_recommendations=5)
        assert len(recs) > 0
        assert recs[0]["item_id"] == "item1"

    def test_content_based(self):
        self.engine.add_item_features("item1", {"category": 1, "price": 5})
        self.engine.add_item_features("item2", {"category": 1, "price": 6})
        self.engine.add_item_features("item3", {"category": 0, "price": 1})
        self.engine.track_interaction("user1", "item1", "purchase")
        recs = self.engine.get_recommendations("user1", n_recommendations=2, method="content")
        assert len(recs) > 0


class TestSentimentAnalyzer:
    def test_positive(self):
        sa = SentimentAnalyzer()
        result = sa.analyze("This product is great and amazing!")
        assert result["sentiment"] == "positive"

    def test_negative(self):
        sa = SentimentAnalyzer()
        result = sa.analyze("Terrible product, broken and awful.")
        assert result["sentiment"] == "negative"


class TestABTestManager:
    def test_create_and_assign(self):
        mgr = ABTestManager()
        mgr.create_test("test1", ["control", "variant_a"])
        variant = mgr.assign_variant("test1", "user1")
        assert variant in ["control", "variant_a"]
        # Consistent assignment
        variant2 = mgr.assign_variant("test1", "user1")
        assert variant == variant2
