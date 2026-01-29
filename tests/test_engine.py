from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.engine import RecommendationEngine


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
    return {
        "track_id": "track1",
        "title": "Song 1",
        "artist": "Artist A",
        "artist_id": "artist-1",
        "album": "Album X",
        "year": 2020,
        "genres": ["rock"],
        "popularity": 75,
        "isrc": "USRC12345678",
    }


@pytest.fixture
def sample_features():
    return {
        "tempo": 120.0,
        "energy": 0.8,
        "valence": 0.5,
        "danceability": 0.6,
        "acousticness": 0.1,
        "instrumentalness": 0.0,
        "liveness": 0.2,
        "speechiness": 0.05,
        "loudness": -5.0,
    }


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
    low_energy_features = sample_features.copy()
    low_energy_features["energy"] = 0.2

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
        sample_features, {"energy_shift": 0.2, "valence_shift": -0.3, "diversity": 0.3}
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

    # Setup mocks
    spotify.get_track_metadata.return_value = sample_metadata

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

    result = await engine.recommend(["track1"], {})

    assert result is not None
    assert "track_id" in result
    assert result["reasoning"]["recommendation_type"] == "audio_features"


@pytest.mark.asyncio
async def test_recommend_no_candidates(mock_services, sample_metadata):
    spotify, reccobeats, cache = mock_services
    engine = RecommendationEngine(spotify, reccobeats, cache)

    # ReccoBeats returns no features → no candidates
    spotify.get_track_metadata.return_value = sample_metadata
    reccobeats.get_audio_features = AsyncMock(return_value=None)

    result = await engine.recommend(["track1"], {})

    assert result is None
