"""
Recommendation Engine - Collaborative + content-based filtering for e-commerce.
"""

import numpy as np
import hashlib
import logging
from typing import List, Dict, Any, Optional
from collections import defaultdict

logger = logging.getLogger(__name__)


class RecommendationEngine:
    """Hybrid recommendation engine using collaborative and content-based filtering."""

    def __init__(self):
        self.user_item_matrix: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.item_features: Dict[str, Dict[str, Any]] = {}
        self.user_profiles: Dict[str, Dict[str, Any]] = {}
        self.interaction_history: List[Dict[str, Any]] = []

    def track_interaction(self, user_id: str, item_id: str, event_type: str, metadata: Dict = None) -> None:
        """Track user-item interaction with weight."""
        weights = {"view": 1.0, "click": 2.0, "add_to_cart": 3.0, "purchase": 5.0, "review": 4.0}
        weight = weights.get(event_type, 1.0)

        self.user_item_matrix[user_id][item_id] += weight
        self.interaction_history.append({
            "user_id": user_id,
            "item_id": item_id,
            "event_type": event_type,
            "weight": weight,
            "timestamp": datetime.now().isoformat(),
        })

    def add_item_features(self, item_id: str, features: Dict[str, Any]) -> None:
        """Register item features for content-based filtering."""
        self.item_features[item_id] = features

    def get_recommendations(
        self,
        user_id: str,
        n_recommendations: int = 10,
        method: str = "hybrid",
    ) -> List[Dict[str, Any]]:
        """Get personalized recommendations for a user."""
        if method == "collaborative":
            return self._collaborative_filter(user_id, n_recommendations)
        elif method == "content":
            return self._content_based_filter(user_id, n_recommendations)
        else:
            # Hybrid: blend collaborative + content-based
            collab_recs = self._collaborative_filter(user_id, n_recommendations * 2)
            content_recs = self._content_based_filter(user_id, n_recommendations * 2)
            return self._blend_scores(collab_recs, content_recs, n_recommendations)

    def _collaborative_filter(self, user_id: str, n: int) -> List[Dict[str, Any]]:
        """User-based collaborative filtering using cosine similarity."""
        if user_id not in self.user_item_matrix:
            return self._get_popular_items(n)

        user_items = self.user_item_matrix[user_id]
        scores: Dict[str, float] = defaultdict(float)

        for other_user, other_items in self.user_item_matrix.items():
            if other_user == user_id:
                continue
            # Compute cosine similarity
            similarity = self._cosine_similarity(user_items, other_items)
            if similarity > 0:
                for item_id, rating in other_items.items():
                    if item_id not in user_items:
                        scores[item_id] += similarity * rating

        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
        return [
            {
                "item_id": item_id,
                "score": round(score, 4),
                "method": "collaborative",
                "features": self.item_features.get(item_id, {}),
            }
            for item_id, score in sorted_items
        ]

    def _content_based_filter(self, user_id: str, n: int) -> List[Dict[str, Any]]:
        """Content-based filtering using item feature similarity."""
        user_items = self.user_item_matrix.get(user_id, {})
        if not user_items:
            return self._get_popular_items(n)

        # Build user preference profile from interacted items
        user_profile = defaultdict(float)
        for item_id, weight in user_items.items():
            features = self.item_features.get(item_id, {})
            for feature, value in features.items():
                if isinstance(value, (int, float)):
                    user_profile[feature] += value * weight

        # Normalize profile
        total_weight = sum(user_items.values()) or 1.0
        for k in user_profile:
            user_profile[k] /= total_weight

        # Score all unseen items
        scores: Dict[str, float] = {}
        for item_id, features in self.item_features.items():
            if item_id in user_items:
                continue
            score = sum(
                user_profile.get(f, 0) * v
                for f, v in features.items()
                if isinstance(v, (int, float))
            )
            scores[item_id] = score

        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
        return [
            {
                "item_id": item_id,
                "score": round(score, 4),
                "method": "content",
                "features": self.item_features.get(item_id, {}),
            }
            for item_id, score in sorted_items
        ]

    def _cosine_similarity(self, dict_a: Dict[str, float], dict_b: Dict[str, float]) -> float:
        """Compute cosine similarity between two sparse vectors."""
        common_keys = set(dict_a.keys()) & set(dict_b.keys())
        if not common_keys:
            return 0.0
        dot = sum(dict_a[k] * dict_b[k] for k in common_keys)
        norm_a = sum(v ** 2 for v in dict_a.values()) ** 0.5
        norm_b = sum(v ** 2 for v in dict_b.values()) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _blend_scores(
        self,
        collab_recs: List[Dict],
        content_recs: List[Dict],
        n: int,
        collab_weight: float = 0.6,
        content_weight: float = 0.4,
    ) -> List[Dict[str, Any]]:
        """Blend collaborative and content-based scores."""
        item_scores: Dict[str, Dict[str, Any]] = {}
        for rec in collab_recs:
            item_id = rec["item_id"]
            item_scores[item_id] = {
                "item_id": item_id,
                "score": rec["score"] * collab_weight,
                "features": rec.get("features", {}),
                "methods": ["collaborative"],
            }
        for rec in content_recs:
            item_id = rec["item_id"]
            if item_id in item_scores:
                item_scores[item_id]["score"] += rec["score"] * content_weight
                item_scores[item_id]["methods"].append("content")
            else:
                item_scores[item_id] = {
                    "item_id": item_id,
                    "score": rec["score"] * content_weight,
                    "features": rec.get("features", {}),
                    "methods": ["content"],
                }

        sorted_items = sorted(item_scores.values(), key=lambda x: x["score"], reverse=True)[:n]
        for item in sorted_items:
            item["score"] = round(item["score"], 4)
            item["method"] = "+".join(item["methods"])
        return sorted_items

    def _get_popular_items(self, n: int) -> List[Dict[str, Any]]:
        """Fallback: return most popular items by total interaction weight."""
        item_totals: Dict[str, float] = defaultdict(float)
        for user_items in self.user_item_matrix.values():
            for item_id, weight in user_items.items():
                item_totals[item_id] += weight

        sorted_items = sorted(item_totals.items(), key=lambda x: x[1], reverse=True)[:n]
        return [
            {
                "item_id": item_id,
                "score": round(score, 4),
                "method": "popular",
                "features": self.item_features.get(item_id, {}),
            }
            for item_id, score in sorted_items
        ]

    def get_similar_items(self, item_id: str, n: int = 5) -> List[Dict[str, Any]]:
        """Find items similar to a given item based on features."""
        target_features = self.item_features.get(item_id, {})
        if not target_features:
            return []

        scores: List[Dict[str, Any]] = []
        for other_id, other_features in self.item_features.items():
            if other_id == item_id:
                continue
            sim = sum(
                target_features.get(k, 0) * v
                for k, v in other_features.items()
                if isinstance(v, (int, float))
            )
            scores.append({"item_id": other_id, "similarity": round(sim, 4)})

        scores.sort(key=lambda x: x["similarity"], reverse=True)
        return scores[:n]
