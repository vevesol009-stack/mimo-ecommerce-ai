"""
API Routes - Endpoints for recommendations, tracking, and A/B tests.
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

from models.recommender import RecommendationEngine
from models.sentiment import SentimentAnalyzer
from models.ab_testing import ABTestManager

router = APIRouter(prefix="/api/v1", tags=["recommendations"])

recommender = RecommendationEngine()
sentiment = SentimentAnalyzer()
ab_manager = ABTestManager()


class InteractionEvent(BaseModel):
    user_id: str
    item_id: str
    event_type: str = Field(..., description="view, click, add_to_cart, purchase, review")


class RecommendationRequest(BaseModel):
    user_id: str
    n_recommendations: int = Field(10, ge=1, le=100)
    method: str = Field("hybrid", description="hybrid, collaborative, or content")


class SentimentRequest(BaseModel):
    text: str


class ABTestCreate(BaseModel):
    test_id: str
    variants: List[str]
    weights: Optional[List[float]] = None


class ABTestMetric(BaseModel):
    test_id: str
    variant: str
    value: float


@router.post("/interact")
async def track_interaction(event: InteractionEvent):
    """Track a user-item interaction."""
    recommender.track_interaction(event.user_id, event.item_id, event.event_type)
    return {"status": "tracked", "event": event.event_type, "user": event.user_id, "item": event.item_id}


@router.post("/recommend")
async def get_recommendations(request: RecommendationRequest):
    """Get personalized product recommendations."""
    recs = recommender.get_recommendations(
        user_id=request.user_id,
        n_recommendations=request.n_recommendations,
        method=request.method,
    )
    return {
        "user_id": request.user_id,
        "method": request.method,
        "count": len(recs),
        "recommendations": recs,
    }


@router.get("/similar/{item_id}")
async def get_similar_items(item_id: str, n: int = Query(5, ge=1, le=50)):
    """Get items similar to a given item."""
    similar = recommender.get_similar_items(item_id, n)
    return {"item_id": item_id, "similar_items": similar, "count": len(similar)}


@router.post("/sentiment")
async def analyze_sentiment(request: SentimentRequest):
    """Analyze sentiment of a product review."""
    result = sentiment.analyze(request.text)
    return {"text": request.text[:100], **result}


@router.post("/ab-tests")
async def create_ab_test(test: ABTestCreate):
    """Create a new A/B test."""
    return ab_manager.create_test(test.test_id, test.variants, test.weights)


@router.post("/ab-tests/assign")
async def assign_ab_variant(test_id: str, user_id: str):
    """Assign a user to an A/B test variant."""
    try:
        variant = ab_manager.assign_variant(test_id, user_id)
        return {"test_id": test_id, "user_id": user_id, "variant": variant}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/ab-tests/metric")
async def record_ab_metric(metric: ABTestMetric):
    """Record a metric for an A/B test."""
    ab_manager.record_metric(metric.test_id, metric.variant, metric.value)
    return {"status": "recorded"}


@router.get("/ab-tests/{test_id}/results")
async def get_ab_results(test_id: str):
    """Get A/B test results."""
    try:
        return ab_manager.get_results(test_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


api_router = router
