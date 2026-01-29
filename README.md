# NextTrack

Privacy-first music recommendation API.

This project provides a stateless, privacy-first recommendation system that enables users to receive high-quality music suggestions without surrendering personal data. By leveraging publicly available music metadata and audio analysis APIs, the system can deliver contextually relevant recommendations based solely on the listening session provided in each request.

## Features

- Privacy-First Architecture: Completely stateless API with no user tracking, profiling, or data persistence.
- High-Quality Recommendations: Contextually appropriate music suggestions using content-based and metadata analysis.
- Flexible Control: Control recommendations through preference parameters like diversity, energy shift, valence shift, and more.
- External Integration: Leverages Soundcharts and Spotify APIs for rich tracking and audio features, with fallbacks to MusicBrainz and Wikidata.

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
  "track_id": "spotify:track:1301WleyT98MSxVHPZCA6M",
  "metadata": {
    "title": "Mr. Brightside",
    "artist": "The Killers",
    "album": "Hot Fuss",
    "year": 2004,
    "genres": ["alternative rock", "indie rock"],
    "duration_ms": 222973
  },
  "confidence": 0.87,
  "reasoning": {
    "primary_match": "High energy and tempo match with listening history",
    "secondary_factors": [
      "Similar genre (alternative rock)",
      "Comparable release era (2004)",
      "Artist popularity aligns with preferences"
    ],
    "diversity_score": 0.62,
    "feature_similarity": 0.91
  }
}
```

## Tech Stack

- **Framework:** Python 3.11+ with FastAPI
- **API Client Libraries:** Spotipy (Spotify), MusicBrainzNGS (MusicBrainz), LyricsGenius (Genius)
- **Caching:** Redis for in-memory caching
- **Data Processing:** NumPy, Pandas for feature analysis
- **Similarity Calculations:** scikit-learn for cosine similarity and distance metrics
- **Testing:** pytest for unit tests, pytest-asyncio for async tests
