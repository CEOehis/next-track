import os
from fastapi import FastAPI, HTTPException, Body
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv

from src.services.spotify import SpotifyService
from src.services.cache import CacheService
from src.core.engine import RecommendationEngine

load_dotenv()

app = FastAPI(
    title="NextTrack API",
    description="Privacy-first music recommendation API (stateless)",
    version="1.0.0"
)

# Initialize services
spotify_service = SpotifyService()
cache_service = CacheService()
engine = RecommendationEngine(spotify_service, cache_service)

# Schemas
class Preferences(BaseModel):
    diversity: float = Field(0.5, ge=0.0, le=1.0)
    energy_shift: float = Field(0.0, ge=-1.0, le=1.0)
    valence_shift: float = Field(0.0, ge=-1.0, le=1.0)
    genre_strictness: float = Field(0.5, ge=0.0, le=1.0)
    recency_bias: float = Field(0.0, ge=-1.0, le=1.0)
    tempo_match: float = Field(0.5, ge=0.0, le=1.0)

class RecommendRequest(BaseModel):
    listening_history: List[str] = Field(..., min_length=1, description="List of track IDs (Spotify IDs or URIs)")
    preferences: Optional[Preferences] = Field(default_factory=Preferences)

class RecommendResponse(BaseModel):
    track_id: str
    metadata: Dict[str, Any]
    confidence: float
    reasoning: Dict[str, Any]

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/recommend", response_model=RecommendResponse)
async def get_recommendation(request: RecommendRequest):
    """
    Generate a music recommendation based on listening history and preferences.
    Stateless: No user data is persisted.
    """
    try:
        # Normalize history IDs (remove spotify:track: prefix if present)
        clean_history = [id.split(':')[-1] for id in request.listening_history]
        
        pref_dict = request.preferences.model_dump() if request.preferences else {}
        
        recommendation = engine.recommend(clean_history, pref_dict)
        
        if not recommendation:
            raise HTTPException(status_code=404, detail="No suitable recommendation found.")
            
        return recommendation
        
    except HTTPException:
        # Re-raise HTTP exceptions (like 404) to avoid generic 500 handler
        raise
    except Exception as e:
        # In production, we'd log this properly
        print(f"API Error: {e}")
        raise HTTPException(status_code=500, detail="An internal error occurred while processing recommendations.")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
