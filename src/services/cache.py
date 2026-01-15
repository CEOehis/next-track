import os
import json
import redis
from typing import Optional, Dict, Any
from dotenv import load_dotenv

load_dotenv()


class CacheService:
    """Cache service using Redis for track metadata, audio features, and ID mappings."""
    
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
    
    def get_spotify_metadata(self, track_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve Spotify track metadata from cache."""
        if not self.redis:
            return None
        data = self.redis.get(f"spotify:meta:{track_id}")
        return json.loads(data) if data else None

    def set_spotify_metadata(self, track_id: str, metadata: Dict[str, Any], ttl: int = 604800):
        """Cache Spotify track metadata (7 days default)."""
        if not self.redis:
            return
        try:
            self.redis.setex(f"spotify:meta:{track_id}", ttl, json.dumps(metadata))
        except Exception as e:
            print(f"Error caching Spotify metadata for {track_id}: {e}")

    # --- Soundcharts UUID Mapping ---
    
    def get_soundcharts_uuid(self, spotify_id: str) -> Optional[str]:
        """Retrieve cached Soundcharts UUID for a Spotify track ID."""
        if not self.redis:
            return None
        return self.redis.get(f"sc:uuid:{spotify_id}")

    def set_soundcharts_uuid(self, spotify_id: str, uuid: str, ttl: int = 2592000):
        """Cache Soundcharts UUID mapping (30 days default)."""
        if not self.redis:
            return
        try:
            self.redis.setex(f"sc:uuid:{spotify_id}", ttl, uuid)
        except Exception as e:
            print(f"Error caching Soundcharts UUID for {spotify_id}: {e}")

    # --- Soundcharts Audio Features ---
    
    def get_audio_features(self, song_uuid: str) -> Optional[Dict[str, Any]]:
        """Retrieve Soundcharts audio features from cache."""
        if not self.redis:
            return None
        data = self.redis.get(f"sc:features:{song_uuid}")
        return json.loads(data) if data else None

    def set_audio_features(self, song_uuid: str, features: Dict[str, Any], ttl: int = 2592000):
        """Cache Soundcharts audio features (30 days default)."""
        if not self.redis:
            return
        try:
            self.redis.setex(f"sc:features:{song_uuid}", ttl, json.dumps(features))
        except Exception as e:
            print(f"Error caching audio features for {song_uuid}: {e}")

    # --- Soundcharts Song Metadata ---
    
    def get_soundcharts_metadata(self, song_uuid: str) -> Optional[Dict[str, Any]]:
        """Retrieve Soundcharts song metadata from cache."""
        if not self.redis:
            return None
        data = self.redis.get(f"sc:meta:{song_uuid}")
        return json.loads(data) if data else None

    def set_soundcharts_metadata(self, song_uuid: str, metadata: Dict[str, Any], ttl: int = 604800):
        """Cache Soundcharts song metadata (7 days default)."""
        if not self.redis:
            return
        try:
            self.redis.setex(f"sc:meta:{song_uuid}", ttl, json.dumps(metadata))
        except Exception as e:
            print(f"Error caching Soundcharts metadata for {song_uuid}: {e}")
