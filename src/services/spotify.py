import os
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
from typing import List, Optional, Dict, Any
from src.models.track import TrackMetadata
from dotenv import load_dotenv

load_dotenv()


class SpotifyService:
    """Service for interacting with Spotify API for metadata and ISRC resolution."""
    
    def __init__(self):
        client_id = os.getenv("SPOTIFY_CLIENT_ID")
        client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")
        
        if not client_id or not client_secret:
            raise RuntimeError(
                "Spotify credentials missing. Please set SPOTIFY_CLIENT_ID and "
                "SPOTIFY_CLIENT_SECRET in your .env file."
            )
            
        auth_manager = SpotifyClientCredentials(
            client_id=client_id, 
            client_secret=client_secret
        )
        self.sp = spotipy.Spotify(auth_manager=auth_manager, requests_timeout=10, retries=3)

    def get_track_metadata(self, track_id: str) -> Optional[Dict[str, Any]]:
        """Fetch track metadata including ISRC for cross-platform mapping."""
        try:
            track_info = self.sp.track(track_id)
            
            if not track_info:
                return None
            
            # Extract ISRC from external_ids if available
            isrc = None
            if track_info.get('external_ids'):
                isrc = track_info['external_ids'].get('isrc')
            
            # Get genres from artist (Spotify doesn't have track-level genres)
            artist_id = track_info['artists'][0]['id']
            artist_info = self.sp.artist(artist_id)
            genres = artist_info.get('genres', []) if artist_info else []
                
            return {
                'track_id': track_id,
                'title': track_info['name'],
                'artist': track_info['artists'][0]['name'],
                'artist_id': artist_id,
                'album': track_info['album']['name'],
                'year': int(track_info['album']['release_date'][:4]) if track_info['album'].get('release_date') else None,
                'duration_ms': track_info['duration_ms'],
                'popularity': track_info['popularity'],
                'isrc': isrc,
                'genres': genres
            }
        except Exception as e:
            print(f"Error fetching track {track_id} from Spotify: {e}")
            return None

    def get_artist_genres(self, artist_id: str) -> List[str]:
        """Get genres for an artist."""
        try:
            artist_info = self.sp.artist(artist_id)
            return artist_info.get('genres', []) if artist_info else []
        except Exception as e:
            print(f"Error fetching artist {artist_id} genres: {e}")
            return []

    def search_tracks_by_artist(self, artist_name: str, exclude_ids: List[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        """Search for tracks by artist name (fallback for recommendations)."""
        try:
            results = self.sp.search(q=f'artist:{artist_name}', type='track', limit=limit)
            tracks = results.get('tracks', {}).get('items', [])
            
            if exclude_ids:
                tracks = [t for t in tracks if t['id'] not in exclude_ids]
            
            return tracks
        except Exception as e:
            print(f"Error searching tracks by artist {artist_name}: {e}")
            return []

    def get_artist_top_tracks(self, artist_id: str, country: str = 'US') -> List[Dict[str, Any]]:
        """Get top tracks for an artist (fallback for recommendations)."""
        try:
            result = self.sp.artist_top_tracks(artist_id, country=country)
            return result.get('tracks', []) if result else []
        except Exception as e:
            print(f"Error fetching top tracks for artist {artist_id}: {e}")
            return []

