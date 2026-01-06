import os
import json
import redis
from typing import Optional, Any
from src.models.track import Track
from dotenv import load_dotenv

load_dotenv()

class CacheService:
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

    def get_track(self, track_id: str) -> Optional[Track]:
        """Retrieve a track from cache."""
        if not self.redis:
            return None
            
        data = self.redis.get(f"track:{track_id}")
        if data:
            try:
                return Track.model_validate_json(data)
            except Exception:
                return None
        return None

    def set_track(self, track: Track, ttl: int = 604800): # Default 7 days
        """Save a track to cache."""
        if not self.redis:
            return
            
        try:
            self.redis.setex(
                f"track:{track.id}",
                ttl,
                track.model_dump_json()
            )
        except Exception as e:
            print(f"Error caching track {track.id}: {e}")

    def get_audio_features(self, track_id: str) -> Optional[dict]:
        """Specific retrieval for audio features if needed separately."""
        if not self.redis:
            return None
        data = self.redis.get(f"features:{track_id}")
        return json.loads(data) if data else None

    def set_audio_features(self, track_id: str, features: dict, ttl: int = 2592000): # 30 days
        """Cache audio features separately."""
        if not self.redis:
            return
        try:
            self.redis.setex(f"features:{track_id}", ttl, json.dumps(features))
        except Exception as e:
            print(f"Error caching features for {track_id}: {e}")
