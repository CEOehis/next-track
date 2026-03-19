# NextTrack

Privacy-first music recommendation API.

This project provides a stateless, privacy-first recommendation system that enables users to receive high-quality music suggestions without surrendering personal data. By leveraging publicly available music metadata and audio analysis APIs, the system can deliver contextually relevant recommendations based solely on the listening session provided in each request.

## Features

- Privacy-First Architecture: Completely stateless API with no user tracking, profiling, or data persistence.
- High-Quality Recommendations: Contextually appropriate music suggestions using content-based and metadata analysis.
- Flexible Control: Control recommendations through preference parameters like diversity, energy shift, valence shift, and more.
- External Integration: Leverages Spotify for metadata mapping and ReccoBeats for rich audio features and fallback algorithmic candidate generation.

## Prerequisites

Before running the application, ensure you have the following installed tools ready:

1. **Python 3.11+**
2. **[uv](https://docs.astral.sh/uv/)**: A lightning-fast package manager.
   - *Install via curl:* `curl -LsSf https://astral.sh/uv/install.sh | sh`
3. **[Redis](https://redis.io/)**: An in-memory cache used heavily by the engine. You can run Redis locally or use a managed cloud offering (like Upstash/Fly.io).

## Setup & Configuration

1. **Install Dependencies:**
   Automatically create the virtual environment and sync locked dependencies using `uv`:
   ```bash
   uv sync
   ```

2. **Configure Environment Variables:**
   Create a `.env` file in the root directory with the necessary secrets:
   ```env
   # Spotify Web API Credentials (Required to fetch track metadata)
   SPOTIFY_CLIENT_ID="your_spotify_id"
   SPOTIFY_CLIENT_SECRET="your_spotify_secret"

   # Redis Configuration (Optional - defaults to localhost:6379)
   REDIS_URL="redis://username:password@your_redis_host:6379"  # Takes precedence
   # OR
   REDIS_HOST="localhost"
   REDIS_PORT=6379
   REDIS_DB=0

   # Debugging Flags
   DISABLE_CACHE="false" # Set to "true" to disable Redis entirely
   ```
3. (Optional): Start the redis server

## Running the Application

Start the local FastAPI development server on port 8000:

```bash
uv run uvicorn src.main:app --reload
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
    "primary_match": "High similarity to session audio profile",
    "feature_similarity": 0.81
  }
}
```

## Tech Stack

- **Framework:** Python 3.11+ with FastAPI
- **API Client Libraries:** Spotipy (Spotify), httpx (ReccoBeats)
- **Caching:** `redis.asyncio` for asynchronous in-memory caching
- **Data Processing:** NumPy for feature vector operations
- **Similarity Calculations:** scikit-learn for cosine similarity
- **Testing:** pytest for unit tests, pytest-asyncio for async tests
