import os
from typing import Any

import httpx
from dotenv import load_dotenv

from src.models.track import AudioFeatures

_ = load_dotenv()


class ReccoBeatsService:
    """Async HTTP client for ReccoBeats API.

    Free, no-auth API providing audio features and track recommendations.
    Base URL: https://api.reccobeats.com/v1

    ID conventions:
    - Recommendations: seeds accept Spotify track IDs
    - Bulk audio features (/v1/audio-features): accepts Spotify track IDs
    - Single audio features (/v1/track/:id/audio-features): uses ReccoBeats UUIDs
    """

    def __init__(self):
        self.base_url = os.getenv(
            "RECCOBEATS_BASE_URL", "https://api.reccobeats.com/v1"
        )
        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=10.0)

    async def get_audio_features(self, spotify_id: str) -> AudioFeatures | None:
        """Get audio features for a track by Spotify ID (via bulk endpoint)."""
        try:
            response = await self.client.get(
                "/audio-features", params=[("ids", spotify_id)]
            )
            response.raise_for_status()
            data = response.json()
            items = data.get("content", [])
            return AudioFeatures.model_validate(items[0]) if items else None
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            print(f"ReccoBeats: error fetching audio features for {spotify_id}: {e}")
            return None

    async def get_bulk_audio_features(
        self, spotify_ids: list[str]
    ) -> dict[str, AudioFeatures]:
        """Get audio features for multiple tracks by Spotify IDs.

        Returns a dict mapping Spotify ID → features dict.
        """
        try:
            params = httpx.QueryParams([("ids", sid) for sid in spotify_ids])
            response = await self.client.get("/audio-features", params=params)
            response.raise_for_status()
            data = response.json()
            items = data.get("content", [])

            # Map by Spotify ID extracted from href
            result = {}
            for item in items:
                href = item.get("href", "")
                if "open.spotify.com/track/" in href:
                    sid = href.split("open.spotify.com/track/")[-1].split("?")[0]
                    result[sid] = AudioFeatures.model_validate(item)
            return result
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            print(f"ReccoBeats: error fetching bulk audio features: {e}")
            return {}

    async def get_recommendations(
        self, seeds: list[str], size: int = 20, **feature_targets: float
    ) -> list[dict[str, Any]]:
        """Get track recommendations with optional audio feature targets.

        Args:
            seeds: List of Spotify track IDs (max 5)
            size: Number of results (1-100)
            **feature_targets: Optional audio feature filters
                (energy, valence, danceability, tempo, acousticness, etc.)
        """
        try:
            params: list = [("size", min(size, 100))]

            # Add seed tracks
            for seed in seeds[:5]:
                params.append(("seeds", seed))

            # Add feature targets (filter out None values)
            for key, value in feature_targets.items():
                if value is not None:
                    params.append((key, value))

            response = await self.client.get("/track/recommendation", params=params)
            response.raise_for_status()
            data = response.json()
            return data.get("content", [])
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            print(f"ReccoBeats: error fetching recommendations: {e}")
            return []

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()
