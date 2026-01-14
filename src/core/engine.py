import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Any, Optional
from src.services.spotify import SpotifyService
from src.services.soundcharts import SoundchartsService
from src.services.cache import CacheService


class RecommendationEngine:
    """Recommendation engine using Soundcharts for audio features with Spotify fallback."""
    
    def __init__(
        self, 
        spotify_service: SpotifyService, 
        soundcharts_service: SoundchartsService,
        cache_service: CacheService
    ):
        self.spotify = spotify_service
        self.soundcharts = soundcharts_service
        self.cache = cache_service
        
        # Internal weights 
        self.weights = {
            'audio_features': 0.50,
            'genre': 0.30,
            'artist': 0.15,
            'year': 0.05
        }
        
        # Weights for metadata-only fallback
        self.fallback_weights = {
            'genre': 0.50,
            'artist': 0.30,
            'year': 0.10,
            'popularity': 0.10
        }

    def _extract_feature_vector(self, features: Dict[str, Any]) -> np.ndarray:
        """Convert audio features dict to a normalized numpy vector."""
        vector = [
            features.get('tempo', 120) / 250.0,
            features.get('energy', 0.5),
            features.get('valence', 0.5),
            features.get('danceability', 0.5),
            features.get('acousticness', 0.5),
            features.get('instrumentalness', 0.0),
            features.get('liveness', 0.2),
            features.get('speechiness', 0.1),
            (features.get('loudness', -10) + 60.0) / 60.0
        ]
        return np.array(vector).reshape(1, -1)

    def _calculate_audio_score(
        self, 
        target_features: Dict[str, Any], 
        candidate_features: Dict[str, Any],
        preferences: Dict[str, float]
    ) -> float:
        """Calculate audio feature similarity with preference shifts."""
        target_vec = self._extract_feature_vector(target_features)
        
        # Apply energy_shift and valence_shift
        shifted_target = target_vec.copy()
        shifted_target[0, 1] = np.clip(
            shifted_target[0, 1] + preferences.get('energy_shift', 0.0), 0.0, 1.0
        )
        shifted_target[0, 2] = np.clip(
            shifted_target[0, 2] + preferences.get('valence_shift', 0.0), 0.0, 1.0
        )
        
        candidate_vec = self._extract_feature_vector(candidate_features)
        return float(cosine_similarity(shifted_target, candidate_vec)[0][0])

    def _calculate_metadata_score(
        self,
        target_meta: Dict[str, Any],
        candidate_meta: Dict[str, Any],
        preferences: Dict[str, float]
    ) -> float:
        """Calculate metadata-only similarity score (fallback)."""
        # Genre match
        target_genres = set(target_meta.get('genres', []))
        candidate_genres = set(candidate_meta.get('genres', []))
        genre_match = 0.0
        if target_genres and candidate_genres:
            common = target_genres.intersection(candidate_genres)
            genre_match = len(common) / max(len(target_genres), len(candidate_genres))
        
        # Artist match
        artist_match = 1.0 if target_meta.get('artist') == candidate_meta.get('artist') else 0.0
        
        # Year proximity
        year_score = 0.5
        if target_meta.get('year') and candidate_meta.get('year'):
            diff = abs(target_meta['year'] - candidate_meta['year'])
            year_score = max(0, 1.0 - (diff / 50.0))
        
        # Popularity similarity
        pop_score = 0.5
        if target_meta.get('popularity') is not None and candidate_meta.get('popularity') is not None:
            pop_diff = abs(target_meta['popularity'] - candidate_meta['popularity'])
            pop_score = max(0, 1.0 - (pop_diff / 100.0))
        
        return (
            genre_match * self.fallback_weights['genre'] +
            artist_match * self.fallback_weights['artist'] +
            year_score * self.fallback_weights['year'] +
            pop_score * self.fallback_weights['popularity']
        )

    def calculate_score(
        self,
        target_meta: Dict[str, Any],
        target_features: Optional[Dict[str, Any]],
        candidate_meta: Dict[str, Any],
        candidate_features: Optional[Dict[str, Any]],
        preferences: Dict[str, float]
    ) -> float:
        """Calculate weighted similarity score between target and candidate."""
        
        # If we have audio features for both, use full scoring
        if target_features and candidate_features:
            audio_sim = self._calculate_audio_score(target_features, candidate_features, preferences)
            
            # Genre match
            target_genres = set(target_meta.get('genres', []))
            candidate_genres = set(candidate_meta.get('genres', []))
            genre_match = 0.0
            if target_genres and candidate_genres:
                common = target_genres.intersection(candidate_genres)
                genre_match = len(common) / max(len(target_genres), len(candidate_genres))
            
            # Artist match
            artist_match = 1.0 if target_meta.get('artist') == candidate_meta.get('artist') else 0.0
            
            # Year proximity
            year_score = 0.5
            if target_meta.get('year') and candidate_meta.get('year'):
                diff = abs(target_meta['year'] - candidate_meta['year'])
                year_score = max(0, 1.0 - (diff / 50.0))
            
            total_score = (
                audio_sim * self.weights['audio_features'] +
                genre_match * self.weights['genre'] +
                artist_match * self.weights['artist'] +
                year_score * self.weights['year']
            )
        else:
            # Fallback to metadata-only scoring
            total_score = self._calculate_metadata_score(target_meta, candidate_meta, preferences)
        
        # Apply diversity preference
        diversity = preferences.get('diversity', 0.0)
        if diversity > 0.5 and total_score > 0.9:
            total_score *= (1.0 - (diversity * 0.2))
        
        return total_score

    async def _resolve_soundcharts_uuid(self, spotify_meta: Dict[str, Any]) -> Optional[str]:
        """Resolve Spotify track to Soundcharts UUID via ISRC or search."""
        # Try ISRC first
        isrc = spotify_meta.get('isrc')
        if isrc:
            result = await self.soundcharts.search_song_by_isrc(isrc)
            if result and result.get('uuid'):
                return result['uuid']
        
        # Fallback to title + artist search
        title = spotify_meta.get('title', '')
        artist = spotify_meta.get('artist', '')
        if title and artist:
            result = await self.soundcharts.search_song(title, artist)
            if result and result.get('uuid'):
                return result['uuid']
        
        return None

    async def recommend(
        self, 
        history_ids: List[str], 
        preferences: Dict[str, float]
    ) -> Optional[Dict[str, Any]]:
        """Main recommendation entry point."""
        if not history_ids:
            return None
        
        # Get metadata for the most recent track (seed)
        last_track_id = history_ids[-1]
        target_meta = self.spotify.get_track_metadata(last_track_id)
        
        if not target_meta:
            return None
        
        # Try to resolve to Soundcharts and get audio features
        target_uuid = await self._resolve_soundcharts_uuid(target_meta)
        target_features = None
        candidates = []
        recommendation_type = "metadata_only"
        
        if target_uuid:
            # Get audio features from Soundcharts
            target_features = await self.soundcharts.get_audio_features(target_uuid)
            
            # Get similar tracks from Soundcharts
            similar_tracks = await self.soundcharts.get_similar_tracks(target_uuid, limit=20)
            
            if similar_tracks:
                recommendation_type = "audio_features"
                for track in similar_tracks:
                    cand_uuid = track.get('uuid')
                    if cand_uuid:
                        cand_meta = await self.soundcharts.get_song_metadata(cand_uuid)
                        cand_features = await self.soundcharts.get_audio_features(cand_uuid)
                        if cand_meta:
                            candidates.append({
                                'uuid': cand_uuid,
                                'metadata': cand_meta,
                                'features': cand_features
                            })
        
        # Fallback: use Spotify's related artists if no Soundcharts candidates
        if not candidates:
            recommendation_type = "metadata_only"
            artist_id = target_meta.get('artist_id')
            if artist_id:
                related_artists = self.spotify.get_related_artists(artist_id)
                for artist in related_artists[:5]:
                    top_tracks = self.spotify.get_artist_top_tracks(artist['id'])
                    for track in top_tracks[:3]:
                        if track['id'] not in history_ids:
                            track_meta = self.spotify.get_track_metadata(track['id'])
                            if track_meta:
                                candidates.append({
                                    'metadata': track_meta,
                                    'features': None
                                })
        
        if not candidates:
            return None
        
        # Score all candidates
        best_candidate = None
        max_score = -1.0
        
        for cand in candidates:
            cand_meta = cand.get('metadata', {})
            cand_features = cand.get('features')
            
            # Skip if already in history
            if cand_meta.get('track_id') in history_ids:
                continue
            
            score = self.calculate_score(
                target_meta, target_features,
                cand_meta, cand_features,
                preferences
            )
            
            if score > max_score:
                max_score = score
                best_candidate = cand
        
        if not best_candidate:
            return None
        
        cand_meta = best_candidate.get('metadata', {})
        
        return {
            "track_id": cand_meta.get('track_id') or best_candidate.get('uuid'),
            "metadata": {
                "title": cand_meta.get('title') or cand_meta.get('name'),
                "artist": cand_meta.get('artist') or cand_meta.get('artistName'),
                "album": cand_meta.get('album'),
                "year": cand_meta.get('year'),
            },
            "confidence": round(max_score, 2),
            "reasoning": {
                "recommendation_type": recommendation_type,
                "primary_match": (
                    "High similarity in audio features and mood" 
                    if recommendation_type == "audio_features" and max_score > 0.7 
                    else "Best available match based on metadata similarity"
                ),
                "feature_similarity": round(max_score, 2)
            }
        }
