import pytest
from unittest.mock import MagicMock
from src.core.engine import RecommendationEngine
from src.models.track import Track, TrackMetadata, AudioFeatures

@pytest.fixture
def mock_services():
    spotify = MagicMock()
    cache = MagicMock()
    return spotify, cache

@pytest.fixture
def sample_track():
    return Track(
        metadata=TrackMetadata(
            track_id="track1",
            title="Song 1",
            artist="Artist A",
            album="Album X",
            year=2020,
            genres=["rock"]
        ),
        features=AudioFeatures(
            tempo=120.0,
            energy=0.8,
            valence=0.5,
            danceability=0.6,
            acousticness=0.1,
            instrumentalness=0.0,
            liveness=0.2,
            speechiness=0.05,
            loudness=-5.0,
            key=1,
            mode=1
        )
    )

def test_calculate_score_similarity(mock_services, sample_track):
    spotify, cache = mock_services
    engine = RecommendationEngine(spotify, cache)
    
    # Identical track should have high score
    score = engine.calculate_score(sample_track, sample_track, {})
    assert score > 0.9

def test_calculate_score_with_shifts(mock_services, sample_track):
    spotify, cache = mock_services
    engine = RecommendationEngine(spotify, cache)
    
    # Energy shift
    low_energy_cand = sample_track.model_copy(deep=True)
    low_energy_cand.features.energy = 0.2
    
    # Comparing high energy target to low energy candidate without shift
    score1 = engine.calculate_score(sample_track, low_energy_cand, {})
    
    # Now shift target energy down
    score2 = engine.calculate_score(sample_track, low_energy_cand, {"energy_shift": -0.6})
    
    # score2 should be higher because we shifted the target towards the candidate
    assert score2 > score1

def test_recommend_logic(mock_services, sample_track):
    spotify, cache = mock_services
    engine = RecommendationEngine(spotify, cache)
    
    # Setup mocks
    cache.get_track.return_value = None
    spotify.get_track.return_value = sample_track
    
    cand1 = sample_track.model_copy(deep=True)
    cand1.metadata.track_id = "track2"
    
    spotify.get_recommendations.return_value = [cand1]
    
    result = engine.recommend(["track1"], {})
    
    assert result is not None
    assert result["track_id"] == "track2"
    assert spotify.get_recommendations.called
    assert cache.set_track.called
