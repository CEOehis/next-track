from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.models.recommendation import RecommendResponse
from src.models.track import TrackMetadata

client = TestClient(app)


@pytest.fixture
def mock_recommendation():
    return RecommendResponse(
        track_id="rec_track_1",
        metadata=TrackMetadata(
            track_id="rec_track_1",
            title="Recommended Song",
            artist="New Artist",
            artist_id="artist_123",
            album="Fresh Album",
            year=2024,
        ),
        confidence=0.85,
        reasoning={
            "recommendation_type": "audio_features",
            "primary_match": "High energy match",
            "feature_similarity": 0.85,
        },
    )


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


@patch("src.main.engine.recommend")
def test_recommend_endpoint_success(mock_recommend, mock_recommendation):
    mock_recommend.return_value = mock_recommendation

    payload = {
        "listening_history": ["spotify:track:4cOdK9PwtZ3S7JF99Th9vt"],
        "preferences": {"diversity": 0.5, "energy_shift": 0.1},
    }

    response = client.post("/recommend", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["track_id"] == "rec_track_1"
    assert data["confidence"] == 0.85
    assert "reasoning" in data
    assert data["reasoning"]["recommendation_type"] == "audio_features"


def test_recommend_endpoint_invalid_payload():
    # Empty history is invalid (min_length=1)
    payload = {"listening_history": [], "preferences": {}}
    response = client.post("/recommend", json=payload)
    assert response.status_code == 422  # Validation Error


@patch("src.main.engine.recommend")
def test_recommend_endpoint_not_found(mock_recommend):
    mock_recommend.return_value = None

    payload = {"listening_history": ["some_id"]}
    response = client.post("/recommend", json=payload)
    assert response.status_code == 404
    assert response.json()["detail"] == "No suitable recommendation found."


@patch("src.main.engine.recommend")
def test_recommend_metadata_fallback(mock_recommend):
    """Test that metadata-only recommendations are properly indicated."""
    mock_recommend.return_value = RecommendResponse(
        track_id="fallback_track",
        metadata=TrackMetadata(
            track_id="fallback_track_1",
            artist_id="artist_987",
            title="Fallback Song",
            artist="Some Artist",
            album="Some Album",
            year=2023,
        ),
        confidence=0.65,
        reasoning={
            "recommendation_type": "metadata_only",
            "primary_match": "Best available match based on metadata similarity",
            "feature_similarity": 0.65,
        },
    )

    payload = {"listening_history": ["track_id"]}
    response = client.post("/recommend", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["reasoning"]["recommendation_type"] == "metadata_only"
