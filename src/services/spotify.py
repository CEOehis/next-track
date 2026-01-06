import os
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
from typing import List, Optional, Dict, Any
from src.models.track import Track, TrackMetadata, AudioFeatures
from dotenv import load_dotenv

load_dotenv()

class SpotifyService:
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

    def get_track(self, track_id: str) -> Optional[Track]:
        """Fetch track metadata and audio features."""
        try:
            track_info = self.sp.track(track_id)
            features_info = self.sp.audio_features(track_id)[0]
            
            if not track_info or not features_info:
                return None
                
            metadata = TrackMetadata(
                track_id=track_id,
                title=track_info['name'],
                artist=track_info['artists'][0]['name'],
                album=track_info['album']['name'],
                year=int(track_info['album']['release_date'][:4]) if track_info['album'].get('release_date') else None,
                duration_ms=track_info['duration_ms'],
                popularity=track_info['popularity']
            )
            
            features = AudioFeatures(
                tempo=features_info['tempo'],
                energy=features_info['energy'],
                valence=features_info['valence'],
                danceability=features_info['danceability'],
                acousticness=features_info['acousticness'],
                instrumentalness=features_info['instrumentalness'],
                liveness=features_info['liveness'],
                speechiness=features_info['speechiness'],
                loudness=features_info['loudness'],
                key=features_info['key'],
                mode=features_info['mode']
            )
            
            return Track(metadata=metadata, features=features)
        except Exception as e:
            print(f"Error fetching track {track_id} from Spotify: {e}")
            return None

    def get_recommendations(self, seed_tracks: List[str], limit: int = 20) -> List[Track]:
        """Get candidate recommendations from Spotify based on seed tracks."""
        try:
            results = self.sp.recommendations(seed_tracks=seed_tracks, limit=limit)
            tracks = []
            
            candidate_ids = [t['id'] for t in results['tracks']]
            # Batch fetch audio features for efficiency
            all_features = self.sp.audio_features(candidate_ids)
            
            for i, t in enumerate(results['tracks']):
                f = all_features[i]
                if not f: continue
                
                metadata = TrackMetadata(
                    track_id=t['id'],
                    title=t['name'],
                    artist=t['artists'][0]['name'],
                    album=t['album']['name'],
                    year=int(t['album']['release_date'][:4]) if t['album'].get('release_date') else None,
                    duration_ms=t['duration_ms'],
                    popularity=t['popularity']
                )
                
                features = AudioFeatures(
                    tempo=f['tempo'],
                    energy=f['energy'],
                    valence=f['valence'],
                    danceability=f['danceability'],
                    acousticness=f['acousticness'],
                    instrumentalness=f['instrumentalness'],
                    liveness=f['liveness'],
                    speechiness=f['speechiness'],
                    loudness=f['loudness'],
                    key=f['key'],
                    mode=f['mode']
                )
                tracks.append(Track(metadata=metadata, features=features))
            
            return tracks
        except Exception as e:
            print(f"Error getting recommendations from Spotify: {e}")
            return []
