from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.core.engine import RecommendationEngine
from src.services.cache import CacheService
from src.services.reccobeats import ReccoBeatsService
from src.services.spotify import SpotifyService

_ = load_dotenv()

app = FastAPI(
    title="NextTrack API",
    description="Privacy-first music recommendation API (stateless)",
    version="1.0.0",
)

# Mount static files
app.mount("/static", StaticFiles(directory="src/static", html=True), name="static")


@app.get("/", response_class=FileResponse)
async def serve_frontend():
    return FileResponse("src/static/index.html")


# Initialize services
spotify_service = SpotifyService()
reccobeats_service = ReccoBeatsService()
cache_service = CacheService()
engine = RecommendationEngine(spotify_service, reccobeats_service, cache_service)


# Schemas
class Preferences(BaseModel):
    diversity: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
    )
    energy_shift: float = Field(default=0.0, ge=-1.0, le=1.0)
    valence_shift: float = Field(default=0.0, ge=-1.0, le=1.0)
    genre_strictness: float = Field(default=0.5, ge=0.0, le=1.0)
    recency_bias: float = Field(default=0.0, ge=-1.0, le=1.0)
    tempo_match: float = Field(default=0.5, ge=0.0, le=1.0)


class RecommendRequest(BaseModel):
    listening_history: list[str] = Field(
        ..., min_length=1, description="List of track IDs (Spotify IDs or URIs)"
    )
    preferences: Preferences | None = Field(default_factory=Preferences)


class RecommendResponse(BaseModel):
    track_id: str
    metadata: dict[str, Any]  # pyright: ignore[reportExplicitAny]
    confidence: float
    reasoning: dict[str, Any]  # pyright: ignore[reportExplicitAny]


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.get("/search")
async def search_tracks(q: str, limit: int = 10):
    """
    Search Spotify for tracks.
    Used by the frontend to build the listening history.
    """
    try:
        results = spotify_service.search_tracks(query=q, limit=limit)
        return {"tracks": results.get("items", [])}
    except Exception as e:
        print(f"Search API Error: {e}")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while searching for tracks.",
        )


@app.post("/recommend", response_model=RecommendResponse)
async def get_recommendation(request: RecommendRequest):
    """
    Generate a music recommendation based on listening history and preferences.
    Stateless: No user data is persisted.

    Response includes `reasoning.recommendation_type`:
    - "audio_features": Full ReccoBeats-powered recommendation
    - "metadata_only": Fallback when audio features unavailable
    """
    try:
        # Normalize history IDs (remove spotify:track: prefix if present)
        clean_history = [id.split(":")[-1] for id in request.listening_history]

        pref_dict = request.preferences.model_dump() if request.preferences else {}

        recommendation = await engine.recommend(clean_history, pref_dict)

        if not recommendation:
            raise HTTPException(
                status_code=404, detail="No suitable recommendation found."
            )

        return recommendation

    except HTTPException:
        raise
    except Exception as e:
        print(f"API Error: {e}")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing recommendations.",
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
