"""
A/B Test Manager - Manages A/B testing for recommendation strategies.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import hashlib

@dataclass
class ABTest:
    test_id: str
    variants: List[str]
    weights: List[float]
    start_time: str
    metrics: Dict[str, List[float]] = field(default_factory=dict)


class ABTestManager:
    """Manages A/B tests for recommendation algorithms."""

    def __init__(self):
        self.active_tests: Dict[str, ABTest] = {}
        self.user_assignments: Dict[str, Dict[str, str]] = {}  # test_id -> {user_id -> variant}

    def create_test(
        self,
        test_id: str,
        variants: List[str],
        weights: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Create a new A/B test."""
        if weights is None:
            weights = [1.0 / len(variants)] * len(variants)

        test = ABTest(
            test_id=test_id,
            variants=variants,
            weights=weights,
            start_time=datetime.now().isoformat(),
            metrics={v: [] for v in variants},
        )
        self.active_tests[test_id] = test
        return {"test_id": test_id, "variants": variants, "weights": weights}

    def assign_variant(self, test_id: str, user_id: str) -> str:
        """Deterministically assign a user to a variant using consistent hashing."""
        if test_id not in self.active_tests:
            raise ValueError(f"Test {test_id} not found")

        # Check for existing assignment
        if test_id in self.user_assignments and user_id in self.user_assignments[test_id]:
            return self.user_assignments[test_id][user_id]

        # Consistent hashing assignment
        hash_val = int(hashlib.md5(f"{test_id}:{user_id}".encode()).hexdigest(), 16)
        test = self.active_tests[test_id]
        cumulative = 0.0
        normalized = (hash_val % 10000) / 10000.0

        assigned_variant = test.variants[0]
        for variant, weight in zip(test.variants, test.weights):
            cumulative += weight
            if normalized < cumulative:
                assigned_variant = variant
                break

        if test_id not in self.user_assignments:
            self.user_assignments[test_id] = {}
        self.user_assignments[test_id][user_id] = assigned_variant

        return assigned_variant

    def record_metric(self, test_id: str, variant: str, value: float) -> None:
        """Record a metric value for a variant."""
        if test_id in self.active_tests:
            test = self.active_tests[test_id]
            if variant in test.metrics:
                test.metrics[variant].append(value)

    def get_results(self, test_id: str) -> Dict[str, Any]:
        """Get results for an A/B test."""
        if test_id not in self.active_tests:
            raise ValueError(f"Test {test_id} not found")

        test = self.active_tests[test_id]
        results = {}
        for variant in test.variants:
            values = test.metrics.get(variant, [])
            results[variant] = {
                "count": len(values),
                "mean": sum(values) / len(values) if values else 0,
                "min": min(values) if values else 0,
                "max": max(values) if values else 0,
            }

        return {
            "test_id": test_id,
            "start_time": test.start_time,
            "total_users": len(self.user_assignments.get(test_id, {})),
            "results": results,
        }
