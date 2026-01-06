import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Any, Optional
from src.models.track import Track, AudioFeatures
from src.services.spotify import SpotifyService
from src.services.cache import CacheService

class RecommendationEngine:
    def __init__(self, spotify_service: SpotifyService, cache_service: CacheService):
        self.spotify = spotify_service
        self.cache = cache_service
        
        # Internal weights 
        self.weights = {
            'audio_features': 0.50,
            'genre': 0.30,
            'artist': 0.15,
            'year': 0.05
        }

    def _extract_feature_vector(self, features: AudioFeatures) -> np.ndarray:
        """Convert AudioFeatures model to a normalized numpy vector."""
        # Selected features for similarity
        vector = [
            features.tempo / 250.0, # Approximate max tempo normalization
            features.energy,
            features.valence,
            features.danceability,
            features.acousticness,
            features.instrumentalness,
            features.liveness,
            features.speechiness,
            (features.loudness + 60.0) / 60.0 # Normalize -60 to 0 range
        ]
        return np.array(vector).reshape(1, -1)

    def calculate_score(self, target_track: Track, candidate: Track, preferences: Dict[str, float]) -> float:
        """Calculate weighted similarity score between target and candidate."""
        if not target_track.features or not candidate.features:
            return 0.0
            
        # 1. Audio Feature Similarity
        target_vec = self._extract_feature_vector(target_track.features)
        
        # Apply energy_shift and valence_shift to target vector for comparison
        shifted_target = target_vec.copy()
        shifted_target[0, 1] = np.clip(shifted_target[0, 1] + preferences.get('energy_shift', 0.0), 0.0, 1.0)
        shifted_target[0, 2] = np.clip(shifted_target[0, 2] + preferences.get('valence_shift', 0.0), 0.0, 1.0)
        
        candidate_vec = self._extract_feature_vector(candidate.features)
        
        audio_sim = cosine_similarity(shifted_target, candidate_vec)[0][0]
        
        # 2. Genre Match (simplistic implementation for now)
        genre_match = 0.0
        target_genres = set(target_track.metadata.genres)
        candidate_genres = set(candidate.metadata.genres)
        if target_genres and candidate_genres:
            common = target_genres.intersection(candidate_genres)
            genre_match = len(common) / max(len(target_genres), len(candidate_genres))
        
        # 3. Artist Match
        artist_match = 1.0 if target_track.metadata.artist == candidate.metadata.artist else 0.0
        
        # 4. Year proximity
        year_score = 1.0
        if target_track.metadata.year and candidate.metadata.year:
            diff = abs(target_track.metadata.year - candidate.metadata.year)
            year_score = max(0, 1.0 - (diff / 50.0)) # Drop to 0 after 50 years difference
            
        # Combine
        total_score = (
            audio_sim * self.weights['audio_features'] +
            genre_match * self.weights['genre'] +
            artist_match * self.weights['artist'] +
            year_score * self.weights['year']
        )
        
        # Apply diversity (if diversity is high, penalize highly similar tracks to promote exploration)
        # diversity: 0.0 = highly similar, 1.0 = highly diverse
        diversity = preferences.get('diversity', 0.0)
        if diversity > 0.5:
            # Shift score: if very similar, reduce score slightly to allow middle-ground candidates
            if audio_sim > 0.9:
                total_score *= (1.0 - (diversity * 0.2))

        return total_score

    def recommend(self, history_ids: List[str], preferences: Dict[str, float]) -> Optional[Dict[str, Any]]:
        """Main recommendation entry point."""
        if not history_ids:
            return None
            
        # Get most recent track as primary seed
        last_track_id = history_ids[-1]
        last_track = self.cache.get_track(last_track_id) or self.spotify.get_track(last_track_id)
        
        if not last_track:
            return None
        
        # Cache if it was a miss
        self.cache.set_track(last_track)
        
        # Generate candidates
        candidates = self.spotify.get_recommendations(seed_tracks=history_ids[-5:])
        
        best_candidate = None
        max_score = -1.0
        
        for cand in candidates:
            # Filter out tracks already in history
            if cand.id in history_ids:
                continue
                
            score = self.calculate_score(last_track, cand, preferences)
            if score > max_score:
                max_score = score
                best_candidate = cand
        
        if not best_candidate:
            return None
            
        return {
            "track_id": best_candidate.id,
            "metadata": best_candidate.metadata.model_dump(),
            "confidence": round(max_score, 2),
            "reasoning": {
                "primary_match": "High similarity in audio features and mood" if max_score > 0.7 else "Best available match based on preferences",
                "feature_similarity": round(max_score, 2)
            }
        }
