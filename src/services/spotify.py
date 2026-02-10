import os
from typing import Any

import spotipy
from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyClientCredentials

from src.models.track import SpotifyArtist, SpotifyTrack, TrackMetadata

load_dotenv()


class SpotifyService:
    """Service for interacting with Spotify API for metadata and ISRC resolution."""

    sp: spotipy.Spotify

    def __init__(self):
        client_id = os.getenv("SPOTIFY_CLIENT_ID")
        client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")

        if not client_id or not client_secret:
            raise RuntimeError(
                "Spotify credentials missing. Please set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET in your .env file."
            )

        auth_manager = SpotifyClientCredentials(
            client_id=client_id, client_secret=client_secret
        )
        self.sp = spotipy.Spotify(
            auth_manager=auth_manager, requests_timeout=10, retries=3
        )

    def get_track_metadata(self, track_id: str) -> TrackMetadata | None:
        """Fetch track metadata including ISRC for cross-platform mapping."""
        try:
            track_info: SpotifyTrack | None
            track_info = self.sp.track(  # pyright: ignore[reportUnknownMemberType]
                track_id
            )

            if not track_info:
                return None

            # Extract ISRC from external_ids if available
            isrc = None
            if track_info.get("external_ids"):
                isrc = track_info["external_ids"].get("isrc")

            # Get genres from artist (Spotify doesn't have track-level genres)
            artist_id = track_info["artists"][0]["id"]

            artist_info: SpotifyArtist | None
            artist_info = self.sp.artist(  # pyright: ignore[reportUnknownMemberType]
                artist_id
            )
            genres = artist_info.get("genres", []) if artist_info else []

            # Get album art (largest image)
            album_art_url = None
            if (
                track_info["album"].get("images")
                and len(track_info["album"]["images"]) > 0
            ):
                album_art_url = track_info["album"]["images"][0]["url"]

            return TrackMetadata(
                track_id=track_id,
                title=track_info["name"],
                artist=track_info["artists"][0]["name"],
                artist_id=artist_id,
                album=track_info["album"]["name"],
                year=(
                    int(track_info["album"]["release_date"][:4])
                    if track_info["album"].get("release_date")
                    else None
                ),
                duration_ms=track_info["duration_ms"],
                popularity=track_info["popularity"],
                genres=genres,
                isrc=isrc,
                album_art_url=album_art_url,
            )
        except Exception as e:
            print(f"Error fetching track {track_id} from Spotify: {e}")
            return None

    def get_artist_genres(self, artist_id: str) -> list[str]:
        """Get genres for an artist."""
        try:
            artist_info = self.sp.artist(artist_id)
            return artist_info.get("genres", []) if artist_info else []
        except Exception as e:
            print(f"Error fetching artist {artist_id} genres: {e}")
            return []

    def search_tracks(self, query: str, limit: int = 10) -> dict[str, Any]:
        """Search Spotify for tracks matching the query."""
        try:
            results = self.sp.search(q=query, type="track", limit=limit)
            return results.get("tracks", {})
        except Exception as e:
            print(f"Error searching tracks: {e}")
            return {"items": []}
