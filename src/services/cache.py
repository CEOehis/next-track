import json
import os
from typing import Any, cast

import redis
from dotenv import load_dotenv

from src.models.track import AudioFeatures, TrackMetadata

_ = load_dotenv()


class CacheService:
    """Cache service using Redis for track metadata and audio features."""

    def __init__(self):
        host = os.getenv("REDIS_HOST", "localhost")
        port = int(os.getenv("REDIS_PORT", 6379))
        db = int(os.getenv("REDIS_DB", 0))

        try:
            self.redis = redis.Redis(host=host, port=port, db=db, decode_responses=True)
            self.redis.ping()
        except Exception as e:
            print(f"Warning: Redis connection failed: {e}. Caching will be disabled.")
            self.redis = None

    # --- Spotify Metadata Caching ---

    def get_spotify_metadata(self, track_id: str) -> TrackMetadata | None:
        """Retrieve Spotify track metadata from cache."""
        if not self.redis:
            return None
        raw = self.redis.get(f"spotify:meta:{track_id}")
        data = cast(bytes | None, raw)
        if not data:
            return None
        return TrackMetadata.model_validate_json(data)

    def set_spotify_metadata(
        self, track_id: str, metadata: TrackMetadata, ttl: int = 604800
    ):
        """Cache Spotify track metadata (7 days default)."""
        if not self.redis:
            return
        try:
            _ = self.redis.setex(
                f"spotify:meta:{track_id}", ttl, metadata.model_dump_json()
            )
        except Exception as e:
            print(f"Error caching Spotify metadata for {track_id}: {e}")

    # --- ReccoBeats Audio Features ---

    def get_audio_features(self, track_id: str) -> AudioFeatures | None:
        """Retrieve audio features from cache (keyed by Spotify ID)."""
        if not self.redis:
            return None
        raw = self.redis.get(f"rb:features:{track_id}")
        data = cast(bytes | None, raw)
        return AudioFeatures.model_validate_json(data) if data else None

    def set_audio_features(
        self, track_id: str, features: AudioFeatures, ttl: int = 2592000
    ):
        """Cache audio features (30 days default)."""
        if not self.redis:
            return
        try:
            _ = self.redis.setex(
                f"rb:features:{track_id}", ttl, features.model_dump_json()
            )
        except Exception as e:
            print(f"Error caching audio features for {track_id}: {e}")

    # --- ReccoBeats Recommendations ---

    def get_recommendations(self, cache_key: str) -> list[dict[str, Any]] | None:
        """Retrieve cached recommendations."""
        if not self.redis:
            return None
        raw = self.redis.get(f"rb:recs:{cache_key}")
        data = cast(bytes | None, raw)
        if not data:
            return None
        return json.loads(data)

    def set_recommendations(
        self, cache_key: str, recs: list[dict[str, Any]], ttl: int = 3600
    ):
        """Cache recommendations (1 hour default)."""
        if not self.redis:
            return
        try:
            self.redis.setex(f"rb:recs:{cache_key}", ttl, json.dumps(recs))
        except Exception as e:
            print(f"Error caching recommendations for {cache_key}: {e}")
