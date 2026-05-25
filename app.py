"""
MiMo E-commerce AI - Main Application
AI-powered recommendation engine using MiMo v2.5 Pro
"""

import os
import uuid
import logging
import asyncio
from datetime import datetime
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from models.recommender import RecommendationEngine
from models.sentiment import SentimentAnalyzer
from models.ab_testing import ABTestManager
from api.routes import api_router
from utils.mimo_client import MiMoClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="MiMo E-commerce AI",
    description="AI-powered e-commerce recommendation and personalization engine",
    version="2.5.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize engines
recommender = RecommendationEngine()
sentiment_analyzer = SentimentAnalyzer()
ab_test_manager = ABTestManager()
mimo_client = MiMoClient()

# Include API routes
app.include_router(api_router)


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_seconds: float
    requests_processed: int


start_time = datetime.now()
request_count = 0


@app.get("/health", response_model=HealthResponse)
async def health_check():
    global request_count
    return HealthResponse(
        status="healthy",
        version="2.5.0",
        uptime_seconds=(datetime.now() - start_time).total_seconds(),
        requests_processed=request_count,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
