import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
from src.main import app
from src.models.track import Track, TrackMetadata, AudioFeatures

client = TestClient(app)

@pytest.fixture
def mock_recommendation():
    return {
        "track_id": "rec_track_1",
        "metadata": {
            "title": "Recommended Song",
            "artist": "New Artist",
            "album": "Fresh Album",
            "year": 2024,
            "genres": ["electronic"]
        },
        "confidence": 0.85,
        "reasoning": {
            "primary_match": "High energy match",
            "feature_similarity": 0.85
        }
    }

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}

@patch("src.main.engine.recommend")
def test_recommend_endpoint_success(mock_recommend, mock_recommendation):
    mock_recommend.return_value = mock_recommendation
    
    payload = {
        "listening_history": ["spotify:track:4cOdK9PwtZ3S7JF99Th9vt"],
        "preferences": {
            "diversity": 0.5,
            "energy_shift": 0.1
        }
    }
    
    response = client.post("/recommend", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert data["track_id"] == "rec_track_1"
    assert data["confidence"] == 0.85
    assert "reasoning" in data

def test_recommend_endpoint_invalid_payload():
    # Empty history is invalid (min_items=1)
    payload = {
        "listening_history": [],
        "preferences": {}
    }
    response = client.post("/recommend", json=payload)
    assert response.status_code == 422 # Validation Error

@patch("src.main.engine.recommend")
def test_recommend_endpoint_not_found(mock_recommend):
    mock_recommend.return_value = None
    
    payload = {
        "listening_history": ["some_id"]
    }
    response = client.post("/recommend", json=payload)
    assert response.status_code == 404
    assert response.json()["detail"] == "No suitable recommendation found."
