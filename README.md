# NextTrack

Privacy-first music recommendation API.

This project provides a stateless, privacy-first recommendation system that enables users to receive high-quality music suggestions without surrendering personal data. By leveraging publicly available music metadata and audio analysis APIs, the system can deliver contextually relevant recommendations based solely on the listening session provided in each request.

## Features

- Privacy-First Architecture: Completely stateless API with no user tracking, profiling, or data persistence.
- High-Quality Recommendations: Contextually appropriate music suggestions using content-based and metadata analysis.
- Flexible Control: Control recommendations through preference parameters like diversity, energy shift, valence shift, and more.
- External Integration: Leverages Spotify for metadata mapping and ReccoBeats for rich audio features and fallback algorithmic candidate generation.

## Setup

First, ensure you have Python 3.11+ installed. The project uses `uv` for dependency management.

```bash
uv sync
```

## Running the Application

To start the FastAPI development server:

```bash
uv run python -m src.main
```

## API Documentation

### GET /search

Search Spotify for tracks. Output is used by the frontend to build the user's initial listening context.

**Query Parameters**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| q | string | Yes | The search query string |
| limit | int | No | The number of results to return (default: 10) |

### POST /recommend

Returns a single recommended track based on listening history and preferences.

**Request Body Schema**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| listening_history | array[string] | Yes | Ordered list of track IDs (Spotify URIs or IDs) |
| preferences | object | No | Preference parameters |

**Preference Parameters**

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| diversity | float | 0.0 - 1.0 | 0.0 = highly similar, 1.0 = highly diverse |
| energy_shift | float | -1.0 - 1.0 | Negative = decrease energy, positive = increase energy |
| valence_shift | float | -1.0 - 1.0 | Negative = more melancholic, positive = more cheerful |
| genre_strictness | float | 0.0 - 1.0 | 0.0 = allow genre exploration, 1.0 = strict genre matching |
| recency_bias | float | -1.0 - 1.0 | Negative = favor older tracks, positive = favor newer tracks |
| tempo_match | float | 0.0 - 1.0 | 0.0 = ignore tempo, 1.0 = strict tempo matching |

**Example Request**

```json
{
  "listening_history": [
    "spotify:track:3n3Ppam7vgaVa1iaRUc9Lp",
    "spotify:track:7qiZfU4dY1lWllzX7mPBB0",
    "spotify:track:0VjIjW4GlUZAMYd2vXMi3b"
  ],
  "preferences": {
    "diversity": 0.6,
    "energy_shift": 0.2,
    "valence_shift": 0.0,
    "genre_strictness": 0.7,
    "recency_bias": 0.1,
    "tempo_match": 0.5
  }
}
```

**Example Response**

```json
{
  "track_id": "1301WleyT98MSxVHPZCA6M",
  "metadata": {
    "track_id": "1301WleyT98MSxVHPZCA6M",
    "title": "Mr. Brightside",
    "artist": "The Killers",
    "artist_id": "0C0XlULifJtAqi6JCcsxC4",
    "album": "Hot Fuss",
    "year": 2004,
    "genres": ["alternative rock", "indie rock"],
    "duration_ms": 222973,
    "popularity": 86,
    "isrc": "USL4D0401826",
    "album_art_url": "https://i.scdn.co/image/ab67616d0000b273b0a701fa1c28c8d8b4db8b84"
  },
  "confidence": 0.81,
  "reasoning": {
    "recommendation_type": "audio_features",
    "session_tracks_used": 3,
    "audio_feature_score": 0.38,
    "genre_score": 0.28,
    "artist_score": 0.1,
    "year_score": 0.05,
    "message": "Strong audio feature match via ReccoBeats hybrid analysis."
  }
}
```

## Tech Stack

- **Framework:** Python 3.11+ with FastAPI
- **API Client Libraries:** Spotipy (Spotify), httpx (ReccoBeats)
- **Caching:** `redis.asyncio` for asynchronous in-memory caching
- **Data Processing:** NumPy, Pandas for feature analysis
- **Similarity Calculations:** scikit-learn for cosine similarity and distance metrics
- **Testing:** pytest for unit tests, pytest-asyncio for async tests
