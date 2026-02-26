import hashlib
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.models.preferences import Preferences
from src.models.track import AudioFeatures, CandidateMetadata, SessionProfile, Track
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
        self.spotify: SpotifyService = spotify_service
        self.reccobeats: ReccoBeatsService = reccobeats_service
        self.cache: CacheService = cache_service

        # Internal weights
        self.weights: dict[str, float] = {
            "audio_features": 0.50,
            "genre": 0.30,
            "artist": 0.15,
            "year": 0.05,
        }

        # Weights for metadata-only fallback
        self.fallback_weights: dict[str, float] = {
            "genre": 0.50,
            "artist": 0.30,
            "year": 0.10,
            "popularity": 0.10,
        }

    def _extract_feature_vector(self, features: AudioFeatures) -> np.ndarray:
        """Convert audio features dict to a normalized numpy vector."""
        vector = [
            features.tempo / 250.0,
            features.energy,
            features.valence,
            features.danceability,
            features.acousticness,
            features.instrumentalness,
            features.liveness,
            features.speechiness,
            (features.loudness + 60.0) / 60.0,
        ]

        return np.array(vector).reshape(1, -1)

    def _build_session_profile(
        self,
        track_data: list[Track],
        decay: float = 0.7,
    ) -> SessionProfile:
        """Aggregate metadata and features across history tracks into a session profile.

        Args:
            track_data: List of Track objects, ordered oldest → newest.
            decay: Exponential decay factor. Higher = more weight on recent tracks.

        Returns:
            Session profile dict with: features_vector, genres, artists,
            avg_year, avg_popularity, raw_features (dict form for _build_target_features).
        """
        n = len(track_data)

        # Exponential decay weights: most recent track gets highest weight
        weights = np.array([decay ** (n - 1 - i) for i in range(n)])
        weights /= weights.sum()  # normalize to sum to 1

        # Aggregate feature vectors (only tracks that have features)
        feature_vecs = []
        feature_weights = []
        for i, td in enumerate(track_data):
            if td.features:
                feature_vecs.append(self._extract_feature_vector(td.features))
                feature_weights.append(weights[i])

        avg_vector = None
        raw_features = None
        if feature_vecs:
            fw = np.array(feature_weights)
            fw /= fw.sum()
            stacked = np.vstack(feature_vecs)  # (k, 9)
            avg_vector = (stacked * fw[:, np.newaxis]).sum(axis=0).reshape(1, -1)

            # Reconstruct a dict form for _build_target_features
            (
                tempo,
                energy,
                valence,
                danceability,
                acousticness,
                instrumentalness,
                liveness,
                speechiness,
                loudness,
            ) = avg_vector.flatten()

            raw_features = AudioFeatures(
                tempo=float(tempo) * 250.0,
                energy=float(energy),
                valence=float(valence),
                danceability=float(danceability),
                acousticness=float(acousticness),
                instrumentalness=float(instrumentalness),
                liveness=float(liveness),
                speechiness=float(speechiness),
                loudness=float(loudness) * 60.0 - 60.0,
            )

        # Union genres, collect artists, weighted year/popularity
        all_genres: set = set()
        all_artists: set = set()
        year_sum = 0.0
        year_weight_sum = 0.0
        pop_sum = 0.0
        pop_weight_sum = 0.0

        for i, td in enumerate(track_data):
            meta = td.metadata
            if not meta:
                continue
            all_genres.update(meta.genres)
            if meta.artist:
                all_artists.add(meta.artist)
            if meta.year:
                year_sum += meta.year * weights[i]
                year_weight_sum += weights[i]
            if meta.popularity is not None:
                pop_sum += meta.popularity * weights[i]
                pop_weight_sum += weights[i]

        return {
            "features_vector": avg_vector,
            "raw_features": raw_features,
            "genres": all_genres,
            "artists": all_artists,
            "avg_year": (year_sum / year_weight_sum) if year_weight_sum > 0 else None,
            "avg_popularity": (
                (pop_sum / pop_weight_sum) if pop_weight_sum > 0 else None
            ),
        }

    def _calculate_session_score(
        self,
        session: SessionProfile,
        candidate_meta: CandidateMetadata,
        candidate_features: AudioFeatures,
        preferences: Preferences,
    ) -> float:
        """Score a candidate against the aggregated session profile."""
        session_vec = session.get("features_vector")

        # Genre overlap against session's union of genres
        cand_genres = set(candidate_meta.get("genres", []))
        genre_match = 0.0
        if session["genres"] and cand_genres:
            common = session["genres"].intersection(cand_genres)
            genre_match = len(common) / max(
                len(session["genres"]), len(cand_genres)
            )

        # Artist match against session's artist set
        artist_match = (
            1.0 if candidate_meta.get("artist") in session["artists"] else 0.0
        )

        # Year proximity to session's weighted average year
        year_score = 0.5
        session_year = session["avg_year"]
        cand_year = candidate_meta.get("year")
        
        if session_year is not None and cand_year is not None:
            diff = abs(session_year - cand_year)
            year_score = max(0, 1.0 - (diff / 50.0))

            # Recency bias: directional boost for newer/older candidates
            recency = preferences.recency_bias
            if recency != 0.0:
                direction = cand_year - session_year
                # Positive recency + newer candidate → bonus; negative + older → bonus
                if (recency > 0 and direction > 0) or (recency < 0 and direction < 0):
                    year_score = min(1.0, year_score + abs(recency) * 0.3)
                else:
                    year_score = max(0.0, year_score - abs(recency) * 0.15)

        if session_vec is not None and candidate_features:
            # Apply preference shifts to session vector
            shifted = session_vec.copy()
            shifted[0, 1] = np.clip(shifted[0, 1] + preferences.energy_shift, 0.0, 1.0)
            shifted[0, 2] = np.clip(shifted[0, 2] + preferences.valence_shift, 0.0, 1.0)
            cand_vec = self._extract_feature_vector(candidate_features)
            audio_sim = float(cosine_similarity(shifted, cand_vec)[0][0])

            # Genre strictness: scale genre weight dynamically (range 0.15–0.45)
            genre_strictness = preferences.genre_strictness
            base_genre = self.weights["genre"]  # 0.30
            genre_w = base_genre * (0.5 + genre_strictness)  # 0.15–0.45
            # Redistribute the difference across audio and artist
            remainder = base_genre - genre_w
            audio_w = self.weights["audio_features"] + remainder * 0.7
            artist_w = self.weights["artist"] + remainder * 0.3

            total = (
                audio_sim * audio_w
                + genre_match * genre_w
                + artist_match * artist_w
                + year_score * self.weights["year"]
            )
        else:
            # Metadata-only fallback using session profile
            pop_score = 0.5
            session_pop = session["avg_popularity"]
            cand_pop = candidate_meta.get("popularity")
            if session_pop is not None and cand_pop is not None:
                pop_diff = abs(session_pop - cand_pop)
                pop_score = max(0, 1.0 - (pop_diff / 100.0))

            # Genre strictness: scale genre weight (range 0.25–0.75)
            genre_strictness = preferences.genre_strictness
            base_genre = self.fallback_weights["genre"]  # 0.50
            genre_w = base_genre * (0.5 + genre_strictness)  # 0.25–0.75
            remainder = base_genre - genre_w
            artist_w = self.fallback_weights["artist"] + remainder * 0.6
            year_w = self.fallback_weights["year"] + remainder * 0.2
            pop_w = self.fallback_weights["popularity"] + remainder * 0.2

            total = (
                genre_match * genre_w
                + artist_match * artist_w
                + year_score * year_w
                + pop_score * pop_w
            )

        # Diversity dampening
        diversity = preferences.diversity
        if diversity > 0.5 and total > 0.9:
            total *= 1.0 - (diversity * 0.2)

        return total

    def _build_target_features(
        self, seed_features: AudioFeatures, preferences: Preferences
    ) -> dict[str, float]:
        """Apply user preferences to seed features → ReccoBeats query params."""
        targets = {}

        # Energy shift
        energy_shift = preferences.energy_shift
        if energy_shift != 0.0:
            targets["energy"] = max(0.0, min(1.0, seed_features.energy + energy_shift))

        # Valence shift
        valence_shift = preferences.valence_shift
        if valence_shift != 0.0:
            targets["valence"] = max(
                0.0, min(1.0, seed_features.valence + valence_shift)
            )

        # Tempo match — pass seed tempo if user wants strong tempo matching
        tempo_match = preferences.tempo_match
        if tempo_match > 0.7 and seed_features.tempo:
            targets["tempo"] = seed_features.tempo

        # Diversity → featureWeight (less diverse = stricter features)
        diversity = preferences.diversity
        targets["featureWeight"] = max(1.0, min(5.0, 1.0 + (1.0 - diversity) * 4.0))

        return targets

    async def recommend(
        self, history_ids: list[str], preferences: Preferences
    ) -> dict[str, Any] | None:
        """Main recommendation entry point using hybrid ReccoBeats + own scoring.

        Aggregates metadata and audio features across all history tracks
        (capped at last 10) to build a session profile, then scores
        candidates against the full session context.
        """
        if not history_ids:
            return None

        # Cap history to last 10 tracks to bound API calls
        history_ids = history_ids[-10:]

        # 1. Fetch metadata + audio features for ALL history tracks
        track_data: list[Track] = []
        any_features = False

        for tid in history_ids:
            meta = self.cache.get_spotify_metadata(tid)
            if not meta:
                meta = self.spotify.get_track_metadata(tid)
                if meta:
                    self.cache.set_spotify_metadata(tid, meta)

            features = self.cache.get_audio_features(tid)
            if not features:
                features = await self.reccobeats.get_audio_features(tid)
                if features:
                    self.cache.set_audio_features(tid, features)

            if features:
                any_features = True

            track_data.append(Track(metadata=meta, features=features))

        # Need at least the last track's metadata to proceed
        if not track_data[-1].metadata:
            return None

        # 2. Build session profile from all history tracks
        session = self._build_session_profile(track_data)

        candidates = []
        recommendation_type = "metadata_only"

        raw_features = session.get("raw_features")
        if any_features and raw_features is not None:
            # Compute target features with user preferences applied
            feature_targets = self._build_target_features(
                raw_features, preferences
            )

            # Use up to last 5 tracks as seeds for ReccoBeats
            seeds = history_ids[-5:]

            # 3. Get candidates from ReccoBeats — cache first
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

                # 4b. Bulk fetch Spotify metadata — cache-first
                bulk_metadata: dict[str, Any] = {}
                uncached_meta_ids: list[str] = []
                for sid in candidate_spotify_ids:
                    cached_meta = self.cache.get_spotify_metadata(sid)
                    if cached_meta:
                        bulk_metadata[sid] = cached_meta
                    else:
                        uncached_meta_ids.append(sid)

                if uncached_meta_ids:
                    fresh_meta = self.spotify.get_bulk_track_metadata(
                        uncached_meta_ids
                    )
                    for sid, meta in fresh_meta.items():
                        self.cache.set_spotify_metadata(sid, meta)
                        bulk_metadata[sid] = meta

                for track in rec_tracks:
                    track_spotify_id = self._extract_spotify_id(track)
                    if not track_spotify_id or track_spotify_id in history_ids:
                        continue

                    cand_features = bulk_features.get(track_spotify_id)
                    cand_spotify_meta = bulk_metadata.get(track_spotify_id)

                    if cand_spotify_meta:
                        cand_meta = {
                            "track_id": track_spotify_id,
                            "title": cand_spotify_meta.title,
                            "artist": cand_spotify_meta.artist,
                            "album": cand_spotify_meta.album,
                            "year": cand_spotify_meta.year,
                            "popularity": cand_spotify_meta.popularity,
                            "genres": cand_spotify_meta.genres,
                        }
                    else:
                        # Fallback to sparse ReccoBeats data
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

        # 5. Score all candidates against the session profile
        best_candidate = None
        max_score = -1.0

        for cand in candidates:
            cand_meta = cand.get("metadata", {})
            cand_features = cand.get("features")

            score = self._calculate_session_score(
                session, cand_meta, cand_features, preferences
            )

            if score > max_score:
                max_score = score
                best_candidate = cand

        if not best_candidate:
            return None

        cand_meta = best_candidate.get("metadata", {})
        track_id = cand_meta.get("track_id")

        # Retrieve Spotify metadata (already cached during candidate scoring)
        final_meta = self.cache.get_spotify_metadata(track_id)
        if not final_meta:
            final_meta = self.spotify.get_track_metadata(track_id)

        return {
            "track_id": track_id,
            "metadata": final_meta,
            "confidence": round(max_score, 2),
            "reasoning": {
                "recommendation_type": recommendation_type,
                "session_tracks_used": len(track_data),
                "primary_match": (
                    "High similarity to session audio profile"
                    if recommendation_type == "audio_features" and max_score > 0.7
                    else "Best available match based on session metadata"
                ),
                "feature_similarity": round(max_score, 2),
            },
        }

    def _extract_spotify_id(self, track: dict[str, Any]) -> str | None:
        """Extract Spotify track ID from ReccoBeats track data."""
        href = track.get("href", "")
        if "open.spotify.com/track/" in href:
            return href.split("open.spotify.com/track/")[-1].split("?")[0]
        return None
