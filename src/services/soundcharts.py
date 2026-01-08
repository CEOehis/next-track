import os
from typing import List, Optional, Dict, Any
from soundcharts import SoundchartsClientAsync
from dotenv import load_dotenv

load_dotenv()


class SoundchartsService:
    """Service for interacting with Soundcharts API for audio features and recommendations."""
    
    def __init__(self):
        app_id = os.getenv("SOUNDCHARTS_APP_ID", "soundcharts")
        api_key = os.getenv("SOUNDCHARTS_API_KEY", "soundcharts")
        
        self.client = SoundchartsClientAsync(app_id=app_id, api_key=api_key)
    
    async def search_song_by_isrc(self, isrc: str) -> Optional[Dict[str, Any]]:
        """Search for a song in Soundcharts by ISRC."""
        try:
            result = await self.client.song.get_song_by_isrc(isrc)
            return result if result else None
        except Exception as e:
            print(f"Error searching song by ISRC {isrc}: {e}")
            return None
    
    async def search_song(self, title: str, artist: str) -> Optional[Dict[str, Any]]:
        """Search for a song by title and artist name."""
        try:
            query = f"{title} {artist}"
            results = await self.client.song.search_song(query, limit=5)
            if results and len(results) > 0:
                # Return best match (first result)
                return results[0]
            return None
        except Exception as e:
            print(f"Error searching song '{title}' by '{artist}': {e}")
            return None
    
    async def get_audio_features(self, song_uuid: str) -> Optional[Dict[str, Any]]:
        """Get audio features for a song by its Soundcharts UUID."""
        try:
            result = await self.client.song.get_song_audio_features(song_uuid)
            return result if result else None
        except Exception as e:
            print(f"Error fetching audio features for {song_uuid}: {e}")
            return None
    
    async def get_similar_tracks(self, song_uuid: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Get similar track recommendations based on a song."""
        try:
            results = await self.client.song.get_similar_songs(song_uuid, limit=limit)
            return results if results else []
        except Exception as e:
            print(f"Error fetching similar tracks for {song_uuid}: {e}")
            return []
    
    async def get_song_metadata(self, song_uuid: str) -> Optional[Dict[str, Any]]:
        """Get full song metadata by UUID."""
        try:
            result = await self.client.song.get_song_metadata(song_uuid)
            return result if result else None
        except Exception as e:
            print(f"Error fetching song metadata for {song_uuid}: {e}")
            return None
