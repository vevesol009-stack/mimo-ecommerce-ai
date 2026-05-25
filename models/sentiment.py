"""
Sentiment Analyzer - Analyzes product reviews.
"""

from typing import Dict, Any

class SentimentAnalyzer:
    """Basic sentiment analysis for product reviews."""
    
    def analyze(self, text: str) -> Dict[str, Any]:
        """Simple keyword-based sentiment analysis."""
        text_lower = text.lower()
        positive = ["great", "excellent", "love", "amazing", "good", "perfect"]
        negative = ["bad", "terrible", "hate", "awful", "poor", "broken"]

        pos_score = sum(1 for w in positive if w in text_lower)
        neg_score = sum(1 for w in negative if w in text_lower)
        
        total = pos_score + neg_score
        if total == 0:
            return {"sentiment": "neutral", "score": 0.0}
        
        score = (pos_score - neg_score) / total
        
        if score > 0.3:
            sentiment = "positive"
        elif score < -0.3:
            sentiment = "negative"
        else:
            sentiment = "neutral"
            
        return {"sentiment": sentiment, "score": round(score, 2)}
