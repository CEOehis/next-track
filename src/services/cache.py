import json
import os
from typing import Any, cast

import redis.asyncio as aioredis
from dotenv import load_dotenv
from redis.exceptions import RedisError

from src.models.track import AudioFeatures, TrackMetadata

_ = load_dotenv()


class CacheService:
    """Cache service using Redis for track metadata and audio features."""

    def __init__(self):
        # Set DISABLE_CACHE=true to bypass Redis entirely (useful for debugging)
        if os.getenv("DISABLE_CACHE", "").lower() == "true":
            self.redis = None
            return

        redis_url = os.getenv("REDIS_URL")
        host = os.getenv("REDIS_HOST", "localhost")
        port = int(os.getenv("REDIS_PORT", 6379))
        db = int(os.getenv("REDIS_DB", 0))

        try:
            if redis_url:
                self.redis = aioredis.from_url(redis_url, decode_responses=True)
            else:
                self.redis = aioredis.Redis(
                    host=host, port=port, db=db, decode_responses=True
                )
            # Cannot ping() in __init__ because it's async now.
            # Connection is established lazily or we assume it works.
        except Exception as e:
            print(f"Warning: Redis connection failed: {e}. Caching will be disabled.")
            self.redis = None

    # --- Spotify Metadata Caching ---

    async def get_spotify_metadata(self, track_id: str) -> TrackMetadata | None:
        """Retrieve Spotify track metadata from cache."""
        if not self.redis:
            return None
        try:
            raw = await self.redis.get(f"spotify:meta:{track_id}")
            data = cast(bytes | str | None, raw)
            if not data:
                return None
            return TrackMetadata.model_validate_json(data)
        except RedisError as e:
            print(f"Redis error getting spotify metadata for {track_id}: {e}")
            return None

    async def set_spotify_metadata(
        self, track_id: str, metadata: TrackMetadata, ttl: int = 604800
    ):
        """Cache Spotify track metadata (7 days default)."""
        if not self.redis:
            return
        try:
            _ = await self.redis.setex(
                f"spotify:meta:{track_id}", ttl, metadata.model_dump_json()
            )
        except RedisError as e:
            print(f"Error caching Spotify metadata for {track_id}: {e}")

    # --- ReccoBeats Audio Features ---

    async def get_audio_features(self, track_id: str) -> AudioFeatures | None:
        """Retrieve audio features from cache (keyed by Spotify ID)."""
        if not self.redis:
            return None
        try:
            raw = await self.redis.get(f"rb:features:{track_id}")
            data = cast(bytes | str | None, raw)
            return AudioFeatures.model_validate_json(data) if data else None
        except RedisError as e:
            print(f"Redis error getting audio features for {track_id}: {e}")
            return None

    async def set_audio_features(
        self, track_id: str, features: AudioFeatures, ttl: int = 2592000
    ):
        """Cache audio features (30 days default)."""
        if not self.redis:
            return
        try:
            _ = await self.redis.setex(
                f"rb:features:{track_id}", ttl, features.model_dump_json()
            )
        except RedisError as e:
            print(f"Error caching audio features for {track_id}: {e}")

    # --- ReccoBeats Recommendations ---

    async def get_recommendations(self, cache_key: str) -> list[dict[str, Any]] | None:
        """Retrieve cached recommendations."""
        if not self.redis:
            return None
        try:
            raw = await self.redis.get(f"rb:recs:{cache_key}")
            data = cast(bytes | str | None, raw)
            if not data:
                return None
            return json.loads(data)
        except RedisError as e:
            print(f"Redis error getting recommendations for {cache_key}: {e}")
            return None

    async def set_recommendations(
        self, cache_key: str, recs: list[dict[str, Any]], ttl: int = 3600
    ):
        """Cache recommendations (1 hour default)."""
        if not self.redis:
            return
        try:
            await self.redis.setex(f"rb:recs:{cache_key}", ttl, json.dumps(recs))
        except RedisError as e:
            print(f"Error caching recommendations for {cache_key}: {e}")
