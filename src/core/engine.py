from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.services.cache import CacheService
from src.services.reccobeats import ReccoBeatsService
from src.services.spotify import SpotifyService


class RecommendationEngine:
    """Recommendation engine using ReccoBeats for audio features with hybrid scoring."""

    def __init__(
        self,
        spotify_service: SpotifyService,
        reccobeats_service: ReccoBeatsService,
        cache_service: CacheService,
    ):
        self.spotify = spotify_service
        self.reccobeats = reccobeats_service
        self.cache = cache_service

        # Internal weights 
        self.weights = {
            "audio_features": 0.50,
            "genre": 0.30,
            "artist": 0.15,
            "year": 0.05,
        }

        # Weights for metadata-only fallback
        self.fallback_weights = {
            "genre": 0.50,
            "artist": 0.30,
            "year": 0.10,
            "popularity": 0.10,
        }

    def _extract_feature_vector(self, features: Dict[str, Any]) -> np.ndarray:
        """Convert audio features dict to a normalized numpy vector."""
        vector = [
            features.get("tempo", 120) / 250.0,
            features.get("energy", 0.5),
            features.get("valence", 0.5),
            features.get("danceability", 0.5),
            features.get("acousticness", 0.5),
            features.get("instrumentalness", 0.0),
            features.get("liveness", 0.2),
            features.get("speechiness", 0.1),
            (features.get("loudness", -10) + 60.0) / 60.0,
        ]
        return np.array(vector).reshape(1, -1)

    def _calculate_audio_score(
        self,
        target_features: Dict[str, Any],
        candidate_features: Dict[str, Any],
        preferences: Dict[str, float],
    ) -> float:
        """Calculate audio feature similarity with preference shifts."""
        target_vec = self._extract_feature_vector(target_features)

        # Apply energy_shift and valence_shift
        shifted_target = target_vec.copy()
        shifted_target[0, 1] = np.clip(
            shifted_target[0, 1] + preferences.get("energy_shift", 0.0), 0.0, 1.0
        )
        shifted_target[0, 2] = np.clip(
            shifted_target[0, 2] + preferences.get("valence_shift", 0.0), 0.0, 1.0
        )

        candidate_vec = self._extract_feature_vector(candidate_features)
        return float(cosine_similarity(shifted_target, candidate_vec)[0][0])

    def _calculate_metadata_score(
        self,
        target_meta: Dict[str, Any],
        candidate_meta: Dict[str, Any],
        preferences: Dict[str, float],
    ) -> float:
        """Calculate metadata-only similarity score (fallback)."""
        # Genre match
        target_genres = set(target_meta.get("genres", []))
        candidate_genres = set(candidate_meta.get("genres", []))
        genre_match = 0.0
        if target_genres and candidate_genres:
            common = target_genres.intersection(candidate_genres)
            genre_match = len(common) / max(len(target_genres), len(candidate_genres))

        # Artist match
        artist_match = (
            1.0 if target_meta.get("artist") == candidate_meta.get("artist") else 0.0
        )

        # Year proximity
        year_score = 0.5
        if target_meta.get("year") and candidate_meta.get("year"):
            diff = abs(target_meta["year"] - candidate_meta["year"])
            year_score = max(0, 1.0 - (diff / 50.0))

        # Popularity similarity
        pop_score = 0.5
        if (
            target_meta.get("popularity") is not None
            and candidate_meta.get("popularity") is not None
        ):
            pop_diff = abs(target_meta["popularity"] - candidate_meta["popularity"])
            pop_score = max(0, 1.0 - (pop_diff / 100.0))

        return (
            genre_match * self.fallback_weights["genre"]
            + artist_match * self.fallback_weights["artist"]
            + year_score * self.fallback_weights["year"]
            + pop_score * self.fallback_weights["popularity"]
        )

    def calculate_score(
        self,
        target_meta: Dict[str, Any],
        target_features: Optional[Dict[str, Any]],
        candidate_meta: Dict[str, Any],
        candidate_features: Optional[Dict[str, Any]],
        preferences: Dict[str, float],
    ) -> float:
        """Calculate weighted similarity score between target and candidate."""

        # If we have audio features for both, use full scoring
        if target_features and candidate_features:
            audio_sim = self._calculate_audio_score(
                target_features, candidate_features, preferences
            )

            # Genre match
            target_genres = set(target_meta.get("genres", []))
            candidate_genres = set(candidate_meta.get("genres", []))
            genre_match = 0.0
            if target_genres and candidate_genres:
                common = target_genres.intersection(candidate_genres)
                genre_match = len(common) / max(
                    len(target_genres), len(candidate_genres)
                )

            # Artist match
            artist_match = (
                1.0
                if target_meta.get("artist") == candidate_meta.get("artist")
                else 0.0
            )

            # Year proximity
            year_score = 0.5
            if target_meta.get("year") and candidate_meta.get("year"):
                diff = abs(target_meta["year"] - candidate_meta["year"])
                year_score = max(0, 1.0 - (diff / 50.0))

            total_score = (
                audio_sim * self.weights["audio_features"]
                + genre_match * self.weights["genre"]
                + artist_match * self.weights["artist"]
                + year_score * self.weights["year"]
            )
        else:
            # Fallback to metadata-only scoring
            total_score = self._calculate_metadata_score(
                target_meta, candidate_meta, preferences
            )

        # Apply diversity preference
        diversity = preferences.get("diversity", 0.0)
        if diversity > 0.5 and total_score > 0.9:
            total_score *= 1.0 - (diversity * 0.2)

        return total_score

    def _build_target_features(
        self, seed_features: Dict[str, Any], preferences: Dict[str, float]
    ) -> Dict[str, float]:
        """Apply user preferences to seed features → ReccoBeats query params."""
        targets = {}

        # Energy shift
        energy_shift = preferences.get("energy_shift", 0.0)
        if energy_shift != 0.0:
            targets["energy"] = max(
                0.0, min(1.0, seed_features.get("energy", 0.5) + energy_shift)
            )

        # Valence shift
        valence_shift = preferences.get("valence_shift", 0.0)
        if valence_shift != 0.0:
            targets["valence"] = max(
                0.0, min(1.0, seed_features.get("valence", 0.5) + valence_shift)
            )

        # Tempo match — pass seed tempo if user wants strong tempo matching
        tempo_match = preferences.get("tempo_match", 0.5)
        if tempo_match > 0.7 and seed_features.get("tempo"):
            targets["tempo"] = seed_features["tempo"]

        # Diversity → featureWeight (less diverse = stricter features)
        diversity = preferences.get("diversity", 0.5)
        targets["featureWeight"] = max(1.0, min(5.0, 1.0 + (1.0 - diversity) * 4.0))

        return targets

    async def recommend(
        self, history_ids: List[str], preferences: Dict[str, float]
    ) -> Optional[Dict[str, Any]]:
        """Main recommendation entry point using hybrid ReccoBeats + own scoring."""
        if not history_ids:
            return None

        # 1. Get metadata for the most recent track (seed) — cache first
        last_track_id = history_ids[-1]
        target_meta = self.cache.get_spotify_metadata(last_track_id)
        if not target_meta:
            target_meta = self.spotify.get_track_metadata(last_track_id)
            if target_meta:
                self.cache.set_spotify_metadata(last_track_id, target_meta)

        if not target_meta:
            return None

        # 2. Get audio features for seed track — cache first
        target_features = self.cache.get_audio_features(last_track_id)
        if not target_features:
            target_features = await self.reccobeats.get_audio_features(last_track_id)
            if target_features:
                self.cache.set_audio_features(last_track_id, target_features)

        candidates = []
        recommendation_type = "metadata_only"

        if target_features:
            # Compute target features with user preferences applied
            feature_targets = self._build_target_features(target_features, preferences)

            # Use up to last 5 tracks as seeds for ReccoBeats
            seeds = history_ids[-5:]

            # 3. Get candidates from ReccoBeats — cache first
            import hashlib

            rec_cache_key = hashlib.md5(
                f"{sorted(seeds)}:{sorted(feature_targets.items())}".encode()
            ).hexdigest()

            rec_tracks = self.cache.get_recommendations(rec_cache_key)
            if not rec_tracks:
                rec_tracks = await self.reccobeats.get_recommendations(
                    seeds=seeds, size=20, **feature_targets
                )
                if rec_tracks:
                    self.cache.set_recommendations(rec_cache_key, rec_tracks)

            if rec_tracks:
                recommendation_type = "audio_features"

                # Extract Spotify IDs from candidates
                candidate_spotify_ids = []
                for track in rec_tracks:
                    spotify_id = self._extract_spotify_id(track)
                    if spotify_id and spotify_id not in history_ids:
                        candidate_spotify_ids.append(spotify_id)

                # 4. Bulk fetch audio features — skip already-cached IDs
                bulk_features = {}
                uncached_ids = []
                for sid in candidate_spotify_ids:
                    cached = self.cache.get_audio_features(sid)
                    if cached:
                        bulk_features[sid] = cached
                    else:
                        uncached_ids.append(sid)

                if uncached_ids:
                    fresh = await self.reccobeats.get_bulk_audio_features(uncached_ids)
                    for sid, features in fresh.items():
                        self.cache.set_audio_features(sid, features)
                        bulk_features[sid] = features

                for track in rec_tracks:
                    track_spotify_id = self._extract_spotify_id(track)
                    if not track_spotify_id or track_spotify_id in history_ids:
                        continue

                    cand_features = bulk_features.get(track_spotify_id)

                    # Build candidate metadata from ReccoBeats data
                    cand_meta = {
                        "track_id": track_spotify_id,
                        "title": track.get("trackTitle"),
                        "artist": (
                            track.get("artists", [{}])[0].get("name")
                            if track.get("artists")
                            else None
                        ),
                        "album": None,
                        "year": None,
                        "popularity": track.get("popularity"),
                        "genres": [],
                    }

                    candidates.append(
                        {"metadata": cand_meta, "features": cand_features}
                    )

        # Fallback: if no ReccoBeats candidates, return None
        if not candidates:
            return None

        # Score all candidates
        best_candidate = None
        max_score = -1.0

        for cand in candidates:
            cand_meta = cand.get("metadata", {})
            cand_features = cand.get("features")

            score = self.calculate_score(
                target_meta, target_features, cand_meta, cand_features, preferences
            )

            if score > max_score:
                max_score = score
                best_candidate = cand

        if not best_candidate:
            return None

        cand_meta = best_candidate.get("metadata", {})
        track_id = cand_meta.get("track_id")
        
        # Fetch full rich metadata from Spotify (includes album_art_url)
        rich_metadata = self.cache.get_spotify_metadata(track_id)
        if not rich_metadata:
            rich_metadata = self.spotify.get_track_metadata(track_id)
            if rich_metadata:
                self.cache.set_spotify_metadata(track_id, rich_metadata)

        # Fallback to basic metadata if Spotify fetch fails
        final_meta = rich_metadata if rich_metadata else {
            "title": cand_meta.get("title"),
            "artist": cand_meta.get("artist"),
            "album": cand_meta.get("album"),
            "year": cand_meta.get("year"),
        }

        return {
            "track_id": track_id,
            "metadata": final_meta,
            "confidence": round(max_score, 2),
            "reasoning": {
                "recommendation_type": recommendation_type,
                "primary_match": (
                    "High similarity in audio features and mood"
                    if recommendation_type == "audio_features" and max_score > 0.7
                    else "Best available match based on metadata similarity"
                ),
                "feature_similarity": round(max_score, 2),
            },
        }

    def _extract_spotify_id(self, track: Dict[str, Any]) -> Optional[str]:
        """Extract Spotify track ID from ReccoBeats track data."""
        href = track.get("href", "")
        if "open.spotify.com/track/" in href:
            return href.split("open.spotify.com/track/")[-1].split("?")[0]
        # If no Spotify href, use ReccoBeats ID as fallback
        return track.get("id")
