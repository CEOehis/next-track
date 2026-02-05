import json
import os
from typing import Any, Dict, List, Optional

import redis
from dotenv import load_dotenv

load_dotenv()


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

    def get_spotify_metadata(self, track_id: str) -> Optional[dict[str, Any]]:
        """Retrieve Spotify track metadata from cache."""
        if not self.redis:
            return None
        data = self.redis.get(f"spotify:meta:{track_id}")
        return json.loads(data) if data else None

    def set_spotify_metadata(
        self, track_id: str, metadata: dict[str, Any], ttl: int = 604800
    ):
        """Cache Spotify track metadata (7 days default)."""
        if not self.redis:
            return
        try:
            self.redis.setex(f"spotify:meta:{track_id}", ttl, json.dumps(metadata))
        except Exception as e:
            print(f"Error caching Spotify metadata for {track_id}: {e}")

    # --- ReccoBeats Audio Features ---

    def get_audio_features(self, track_id: str) -> Optional[dict[str, Any]]:
        """Retrieve audio features from cache (keyed by Spotify ID)."""
        if not self.redis:
            return None
        data = self.redis.get(f"rb:features:{track_id}")
        return json.loads(data) if data else None

    def set_audio_features(
        self, track_id: str, features: dict[str, Any], ttl: int = 2592000
    ):
        """Cache audio features (30 days default)."""
        if not self.redis:
            return
        try:
            self.redis.setex(f"rb:features:{track_id}", ttl, json.dumps(features))
        except Exception as e:
            print(f"Error caching audio features for {track_id}: {e}")

    # --- ReccoBeats Recommendations ---

    def get_recommendations(self, cache_key: str) -> Optional[list[dict[str, Any]]]:
        """Retrieve cached recommendations."""
        if not self.redis:
            return None
        data = self.redis.get(f"rb:recs:{cache_key}")
        return json.loads(data) if data else None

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
