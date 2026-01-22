import pytest
from unittest.mock import MagicMock, AsyncMock
from src.core.engine import RecommendationEngine


@pytest.fixture
def mock_services():
    spotify = MagicMock()
    soundcharts = MagicMock()
    cache = MagicMock()
    return spotify, soundcharts, cache


@pytest.fixture
def sample_metadata():
    return {
        'track_id': 'track1',
        'title': 'Song 1',
        'artist': 'Artist A',
        'artist_id': 'artist-1',
        'album': 'Album X',
        'year': 2020,
        'genres': ['rock'],
        'popularity': 75,
        'isrc': 'USRC12345678'
    }


@pytest.fixture
def sample_features():
    return {
        'tempo': 120.0,
        'energy': 0.8,
        'valence': 0.5,
        'danceability': 0.6,
        'acousticness': 0.1,
        'instrumentalness': 0.0,
        'liveness': 0.2,
        'speechiness': 0.05,
        'loudness': -5.0
    }


def test_calculate_score_with_audio_features(mock_services, sample_metadata, sample_features):
    spotify, soundcharts, cache = mock_services
    engine = RecommendationEngine(spotify, soundcharts, cache)
    
    # Identical features should have high score
    score = engine.calculate_score(
        sample_metadata, sample_features,
        sample_metadata, sample_features,
        {}
    )
    assert score > 0.9


def test_calculate_score_metadata_only(mock_services, sample_metadata):
    spotify, soundcharts, cache = mock_services
    engine = RecommendationEngine(spotify, soundcharts, cache)
    
    # No audio features, uses metadata fallback
    score = engine.calculate_score(
        sample_metadata, None,
        sample_metadata, None,
        {}
    )
    # Same metadata should still score well
    assert score > 0.5


def test_calculate_score_with_energy_shift(mock_services, sample_metadata, sample_features):
    spotify, soundcharts, cache = mock_services
    engine = RecommendationEngine(spotify, soundcharts, cache)
    
    # Low energy candidate
    low_energy_features = sample_features.copy()
    low_energy_features['energy'] = 0.2
    
    # Without shift
    score1 = engine.calculate_score(
        sample_metadata, sample_features,
        sample_metadata, low_energy_features,
        {}
    )
    
    # With energy shift towards low energy
    score2 = engine.calculate_score(
        sample_metadata, sample_features,
        sample_metadata, low_energy_features,
        {'energy_shift': -0.6}
    )
    
    # score2 should be higher because we shifted target towards candidate
    assert score2 > score1


@pytest.mark.asyncio
async def test_recommend_with_soundcharts(mock_services, sample_metadata, sample_features):
    spotify, soundcharts, cache = mock_services
    engine = RecommendationEngine(spotify, soundcharts, cache)
    
    # Setup mocks
    spotify.get_track_metadata.return_value = sample_metadata
    soundcharts.search_song_by_spotify_id = AsyncMock(return_value={'uuid': 'sc-uuid-123'})
    soundcharts.search_song_by_isrc = AsyncMock(return_value=None)
    soundcharts.get_audio_features = AsyncMock(return_value=sample_features)
    soundcharts.get_similar_tracks = AsyncMock(return_value=[{'uuid': 'sc-uuid-456'}])
    soundcharts.get_song_metadata = AsyncMock(return_value={
        'title': 'Similar Song',
        'artist': 'Artist B',
        'album': 'Album Y',
        'year': 2021
    })
    
    result = await engine.recommend(['track1'], {})
    
    assert result is not None
    assert 'track_id' in result
    assert result['reasoning']['recommendation_type'] == 'audio_features'


@pytest.mark.asyncio
async def test_recommend_fallback_to_metadata(mock_services, sample_metadata):
    spotify, soundcharts, cache = mock_services
    engine = RecommendationEngine(spotify, soundcharts, cache)
    
    # Setup mocks - Soundcharts returns nothing, falls back to Spotify
    spotify.get_track_metadata.return_value = sample_metadata
    soundcharts.search_song_by_spotify_id = AsyncMock(return_value=None)
    soundcharts.search_song_by_isrc = AsyncMock(return_value=None)
    
    # Fallback via related artists
    spotify.get_related_artists.return_value = [{'id': 'artist-2'}]
    spotify.get_artist_top_tracks.return_value = [{'id': 'fallback-track'}]
    
    fallback_meta = sample_metadata.copy()
    fallback_meta['track_id'] = 'fallback-track'
    fallback_meta['title'] = 'Fallback Song'
    spotify.get_track_metadata.side_effect = [sample_metadata, fallback_meta]
    
    result = await engine.recommend(['track1'], {})
    
    assert result is not None
    assert result['reasoning']['recommendation_type'] == 'metadata_only'
