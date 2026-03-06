from typing import Any

from pydantic import BaseModel, Field

from src.models.preferences import Preferences
from src.models.track import TrackMetadata


class RecommendRequest(BaseModel):
    listening_history: list[str] = Field(
        ...,
        min_length=1,
        description="A list of recent Spotify track IDs or Spotify URIs representing the user's current listening context. Max 10.",
    )
    preferences: Preferences = Field(
        default_factory=Preferences,
        description="Optional weights and tunings to steer the recommendation algorithm (e.g., higher valence, stricter genre matching).",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "listening_history": [
                    "4EWCNWgDS8707fNSZ1oaA5",
                    "5g1vtHqi9uV7xtYeCcFOBx",
                    "0UtnpKaReKUg2GquaSxCyD",
                ],
                "preferences": {
                    "diversity": 0.5,
                    "energy_shift": 0,
                    "valence_shift": 0,
                    "genre_strictness": 0.5,
                    "recency_bias": 0,
                    "tempo_match": 0.5,
                },
            },
        }
    }


class RecommendResponse(BaseModel):
    track_id: str = Field(description="The Spotify ID of the recommended track.")
    metadata: TrackMetadata = Field(
        description="Full metadata for the recommended track (title, artist, album art, etc)."
    )
    confidence: float = Field(
        description="Internal engine confidence score (0.0 to 1.0) indicating how well the track matches the session profile and user preferences."
    )
    reasoning: dict[str, Any] = Field(
        description="Debug info detailing why this track was chosen, including the strategy used ('audio_features' vs 'metadata_only') and which history tracks influenced it."
    )  # pyright: ignore[reportExplicitAny]
