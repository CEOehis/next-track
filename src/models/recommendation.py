from typing import Any

from pydantic import BaseModel, Field

from src.models.preferences import Preferences
from src.models.track import TrackMetadata


class RecommendRequest(BaseModel):
    listening_history: list[str] = Field(
        ..., min_length=1, description="List of track IDs (Spotify IDs or URIs)"
    )
    preferences: Preferences = Field(default_factory=Preferences)


class RecommendResponse(BaseModel):
    track_id: str
    metadata: TrackMetadata
    confidence: float
    reasoning: dict[str, Any]  # pyright: ignore[reportExplicitAny]
