import asyncio
import os
from typing import Any

import requests
import spotipy
from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyClientCredentials

from src.core.logger import logger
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

    async def get_track_metadata(self, track_id: str) -> TrackMetadata | None:
        """Fetch track metadata including ISRC for cross-platform mapping."""
        try:
            track_info: SpotifyTrack | None
            track_info = await asyncio.to_thread(
                self.sp.track,  # pyright: ignore[reportUnknownMemberType]
                track_id,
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
            artist_info = await asyncio.to_thread(
                self.sp.artist,  # pyright: ignore[reportUnknownMemberType]
                artist_id,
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
        except (spotipy.SpotifyException, requests.exceptions.RequestException) as e:
            logger.error(f"Error fetching track {track_id} from Spotify: {e}")
            return None

    async def get_bulk_track_metadata(
        self, track_ids: list[str]
    ) -> dict[str, TrackMetadata]:
        """Fetch metadata for multiple tracks in bulk (max 50 per call).

        Uses sp.tracks() and sp.artists() for batch fetching,
        reducing N+N serial API calls to 2 bulk calls.
        """
        result: dict[str, TrackMetadata] = {}
        if not track_ids:
            return result

        try:
            # Filter out malformed IDs (Spotify IDs are strictly 22 base62 chars)
            valid_ids = [
                tid for tid in track_ids if tid and len(tid) == 22 and tid.isalnum()
            ]
            if not valid_ids:
                return result

            tracks_response = await asyncio.to_thread(
                self.sp.tracks,  # pyright: ignore[reportUnknownMemberType]
                valid_ids[:40],
            )
            if not tracks_response:
                return result
            tracks_list: list[SpotifyTrack] = tracks_response.get("tracks", [])

            # Collect unique artist IDs for bulk genre fetch
            artist_ids: list[str] = []
            for track_info in tracks_list:
                if track_info and track_info["artists"]:
                    aid = track_info["artists"][0]["id"]
                    if aid not in artist_ids:
                        artist_ids.append(aid)

            # Bulk fetch artist info (max 50)
            artist_genres: dict[str, list[str]] = {}
            if artist_ids:
                valid_aids = [
                    aid
                    for aid in artist_ids
                    if aid and len(aid) == 22 and aid.isalnum()
                ]
                if valid_aids:
                    artists_response = await asyncio.to_thread(
                        self.sp.artists,  # pyright: ignore[reportUnknownMemberType]
                        valid_aids[:40],
                    )
                    if artists_response:
                        for artist_info in artists_response.get("artists", []):
                            if artist_info:
                                artist_genres[artist_info["id"]] = artist_info.get(
                                    "genres", []
                                )

            # Build TrackMetadata for each track
            for track_info in tracks_list:
                if not track_info:
                    continue

                tid = track_info["id"]
                artist_id = track_info["artists"][0]["id"]
                genres = artist_genres.get(artist_id, [])

                isrc = None
                if track_info.get("external_ids"):
                    isrc = track_info["external_ids"].get("isrc")

                album_art_url = None
                if (
                    track_info["album"].get("images")
                    and len(track_info["album"]["images"]) > 0
                ):
                    album_art_url = track_info["album"]["images"][0]["url"]

                result[tid] = TrackMetadata(
                    track_id=tid,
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
        except (spotipy.SpotifyException, requests.exceptions.RequestException) as e:
            logger.error(f"Error bulk-fetching tracks from Spotify: {e}", exc_info=True)

        return result

    async def search_tracks(self, query: str, limit: int = 10) -> dict[str, Any]:
        """Search Spotify for tracks matching the query."""
        try:
            results = await asyncio.to_thread(
                self.sp.search, q=query, type="track", limit=limit
            )
            return results.get("tracks", {}) if results else {"items": []}
        except (spotipy.SpotifyException, requests.exceptions.RequestException) as e:
            logger.error(f"Error searching tracks: {e}")
            return {"items": []}
