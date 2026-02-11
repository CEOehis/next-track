from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.engine import RecommendationEngine
from src.models.preferences import Preferences
from src.models.track import AudioFeatures, Track, TrackMetadata


@pytest.fixture
def mock_services():
    spotify = MagicMock()
    reccobeats = MagicMock()
    cache = MagicMock()
    # Cache should miss (return None) so tests exercise the API mocks
    cache.get_spotify_metadata.return_value = None
    cache.get_audio_features.return_value = None
    cache.get_recommendations.return_value = None
    return spotify, reccobeats, cache


@pytest.fixture
def sample_metadata():
    return TrackMetadata(
        track_id="track1",
        title="Song 1",
        artist="Artist A",
        artist_id="artist-1",
        album="Album X",
        year=2020,
        genres=["rock"],
        popularity=75,
        isrc="USRC12345678",
    )


@pytest.fixture
def sample_features():
    return AudioFeatures(
        tempo=120.0,
        key=4,
        mode=5,
        energy=0.8,
        valence=0.5,
        danceability=0.6,
        acousticness=0.1,
        instrumentalness=0.0,
        liveness=0.2,
        speechiness=0.05,
        loudness=-5.0,
    )


def test_calculate_score_with_audio_features(
    mock_services, sample_metadata, sample_features
):
    spotify, reccobeats, cache = mock_services
    engine = RecommendationEngine(spotify, reccobeats, cache)

    # Identical features should have high score
    score = engine.calculate_score(
        sample_metadata, sample_features, sample_metadata, sample_features, {}
    )
    assert score > 0.9


def test_calculate_score_metadata_only(mock_services, sample_metadata):
    spotify, reccobeats, cache = mock_services
    engine = RecommendationEngine(spotify, reccobeats, cache)

    # No audio features, uses metadata fallback
    score = engine.calculate_score(sample_metadata, None, sample_metadata, None, {})
    # Same metadata should still score well
    assert score > 0.5


def test_calculate_score_with_energy_shift(
    mock_services, sample_metadata, sample_features
):
    spotify, reccobeats, cache = mock_services
    engine = RecommendationEngine(spotify, reccobeats, cache)

    # Low energy candidate
    low_energy_features = sample_features.model_copy(update={"energy": 0.2})

    # Without shift
    score1 = engine.calculate_score(
        sample_metadata, sample_features, sample_metadata, low_energy_features, {}
    )

    # With energy shift towards low energy
    score2 = engine.calculate_score(
        sample_metadata,
        sample_features,
        sample_metadata,
        low_energy_features,
        {"energy_shift": -0.6},
    )

    # score2 should be higher because we shifted target towards candidate
    assert score2 > score1


def test_build_target_features(mock_services, sample_features):
    """Test that user preferences are correctly mapped to ReccoBeats query params."""
    spotify, reccobeats, cache = mock_services
    engine = RecommendationEngine(spotify, reccobeats, cache)

    targets = engine._build_target_features(
        sample_features,
        Preferences(energy_shift=0.2, valence_shift=-0.3, diversity=0.3),
    )

    assert targets["energy"] == pytest.approx(1.0)  # 0.8 + 0.2 = 1.0
    assert targets["valence"] == pytest.approx(0.2)  # 0.5 - 0.3 = 0.2
    assert targets["featureWeight"] >= 1.0


@pytest.mark.asyncio
async def test_recommend_with_audio_features(
    mock_services, sample_metadata, sample_features
):
    spotify, reccobeats, cache = mock_services
    engine = RecommendationEngine(spotify, reccobeats, cache)

    # Candidate metadata returned by Spotify
    candidate_meta = sample_metadata.model_copy(
        update={
            "track_id": "rec_track_1",
            "title": "Similar Song",
            "artist": "Artist B",
            "artist_id": "artist-2",
            "genres": ["rock"],
        }
    )

    # Return appropriate metadata for history and candidate tracks
    spotify.get_track_metadata.side_effect = lambda tid: (
        sample_metadata if tid == "track1" else candidate_meta
    )

    # ReccoBeats returns audio features and recommendations
    reccobeats.get_audio_features = AsyncMock(return_value=sample_features)
    reccobeats.get_recommendations = AsyncMock(
        return_value=[
            {
                "id": "rb-uuid-456",
                "trackTitle": "Similar Song",
                "artists": [
                    {
                        "id": "a2",
                        "name": "Artist B",
                        "href": "https://open.spotify.com/artist/xxx",
                    }
                ],
                "href": "https://open.spotify.com/track/rec_track_1",
                "popularity": 70,
            }
        ]
    )
    reccobeats.get_bulk_audio_features = AsyncMock(
        return_value={"rec_track_1": sample_features}
    )

    result = await engine.recommend(["track1"], Preferences())

    assert result is not None
    assert "track_id" in result
    assert result["reasoning"]["recommendation_type"] == "audio_features"
    # With enriched metadata, confidence should be well above this threshold
    assert result["confidence"] > 0.6


@pytest.mark.asyncio
async def test_recommend_no_candidates(mock_services, sample_metadata):
    spotify, reccobeats, cache = mock_services
    engine = RecommendationEngine(spotify, reccobeats, cache)

    # ReccoBeats returns no features → no candidates
    spotify.get_track_metadata.return_value = sample_metadata
    reccobeats.get_audio_features = AsyncMock(return_value=None)

    result = await engine.recommend(["track1"], Preferences())

    assert result is None


def test_build_session_profile(mock_services, sample_features):
    """Test that session profile correctly aggregates features and metadata."""
    spotify, reccobeats, cache = mock_services
    engine = RecommendationEngine(spotify, reccobeats, cache)

    track_data = [
        Track(
            metadata=TrackMetadata(
                track_id="track1",
                title="Song 1",
                artist="Artist A",
                artist_id="artist-1",
                album="Album X",
                year=2018,
                genres=["rock", "indie"],
                popularity=60,
            ),
            features=sample_features,
        ),
        Track(
            metadata=TrackMetadata(
                track_id="track2",
                title="Song 2",
                artist="Artist B",
                artist_id="artist-2",
                album="Album Y",
                year=2022,
                genres=["pop", "indie"],
                popularity=80,
            ),
            features=sample_features.model_copy(update={"energy": 0.4, "valence": 0.9}),
        ),
    ]

    profile = engine._build_session_profile(track_data)

    # Genre union: rock, indie, pop
    assert profile["genres"] == {"rock", "indie", "pop"}
    # Both artists present
    assert profile["artists"] == {"Artist A", "Artist B"}
    # Features vector exists
    assert profile["features_vector"] is not None

    # raw_features reconstructed
    # More recent track (index 1) should have higher weight,
    # so avg energy should be closer to 0.4 than 0.8
    assert profile["raw_features"].energy is not None
    assert profile["raw_features"].energy < 0.65

    # Year should be weighted toward 2022
    assert profile["avg_year"] > 2019


@pytest.mark.asyncio
async def test_recommend_multi_track_history(
    mock_services, sample_metadata, sample_features
):
    """Test that recommend() fetches metadata for all history tracks."""
    spotify, reccobeats, cache = mock_services
    engine = RecommendationEngine(spotify, reccobeats, cache)

    meta_a = sample_metadata.model_copy(update={"track_id": "t1", "genres": ["rock"]})
    meta_b = sample_metadata.model_copy(update={"track_id": "t2", "genres": ["pop"]})
    meta_rec = sample_metadata.model_copy(
        update={"track_id": "rec_track_2", "genres": ["rock", "pop"]}
    )

    # Return different metadata for each track (including candidate)
    spotify.get_track_metadata.side_effect = lambda tid: (
        meta_a
        if tid == "t1"
        else meta_b if tid == "t2" else meta_rec if tid == "rec_track_2" else None
    )

    reccobeats.get_audio_features = AsyncMock(return_value=sample_features)
    reccobeats.get_recommendations = AsyncMock(
        return_value=[
            {
                "id": "rb-uuid-789",
                "trackTitle": "Multi Rec",
                "artists": [{"id": "a3", "name": "Artist C", "href": ""}],
                "href": "https://open.spotify.com/track/rec_track_2",
                "popularity": 65,
            }
        ]
    )
    reccobeats.get_bulk_audio_features = AsyncMock(
        return_value={"rec_track_2": sample_features}
    )

    result = await engine.recommend(["t1", "t2"], Preferences())

    assert result is not None
    assert result["reasoning"]["session_tracks_used"] == 2
    # History + candidate metadata should have been fetched
    assert spotify.get_track_metadata.call_count >= 3


@pytest.mark.asyncio
async def test_candidate_metadata_enrichment(
    mock_services, sample_metadata, sample_features
):
    """Test that enriching candidates with Spotify metadata produces scores above threshold"""
    spotify, reccobeats, cache = mock_services
    engine = RecommendationEngine(spotify, reccobeats, cache)

    # Candidate with matching genre and similar year
    candidate_meta = sample_metadata.model_copy(
        update={
            "track_id": "enriched_track",
            "title": "Enriched Song",
            "artist": "Artist B",
            "artist_id": "artist-2",
            "genres": ["rock"],
            "year": 2021,
            "popularity": 70,
        }
    )

    spotify.get_track_metadata.side_effect = lambda tid: (
        sample_metadata if tid == "track1" else candidate_meta
    )

    reccobeats.get_audio_features = AsyncMock(return_value=sample_features)
    reccobeats.get_recommendations = AsyncMock(
        return_value=[
            {
                "id": "rb-uuid-enrich",
                "trackTitle": "Enriched Song",
                "artists": [{"id": "a2", "name": "Artist B", "href": ""}],
                "href": "https://open.spotify.com/track/enriched_track",
                "popularity": 70,
            }
        ]
    )
    reccobeats.get_bulk_audio_features = AsyncMock(
        return_value={"enriched_track": sample_features}
    )

    result = await engine.recommend(["track1"], Preferences())

    assert result is not None
    # With enriched metadata (matching genre, close year, audio features),
    # score should be well above this threshold
    assert (
        result["confidence"] > 0.7
    ), f"Expected confidence > 0.7 with enriched metadata, got {result['confidence']}"
