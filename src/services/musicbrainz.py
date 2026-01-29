from typing import Any, Dict, List, Optional

import musicbrainzngs


class MusicBrainzService:
    def __init__(
        self,
        app_name: str = "NextTrack",
        version: str = "1.0",
        contact: str = "your-email@example.com",
    ):
        musicbrainzngs.set_useragent(app_name, version, contact)

    def get_artist_genres(self, artist_name: str) -> List[str]:
        """Search for an artist and return their associated genres/tags."""
        try:
            result = musicbrainzngs.search_artists(artist=artist_name, limit=5)
            genres = set()

            for artist in result.get("artist-list", []):
                # Only check if the name is an exact match or very close
                if artist["name"].lower() == artist_name.lower():
                    # Tags are often used for genres in MB
                    for tag in artist.get("tag-list", []):
                        genres.add(tag["name"].lower())

            return list(genres)
        except Exception as e:
            print(
                f"Error fetching artist genres from MusicBrainz for {artist_name}: {e}"
            )
            return []

    def enrich_track_metadata(
        self, artist_name: str, track_title: str
    ) -> Dict[str, Any]:
        """Attempt to find additional metadata for a track."""
        try:
            result = musicbrainzngs.search_recordings(
                artist=artist_name, recording=track_title, limit=3
            )
            extra_metadata = {}

            for recording in result.get("recording-list", []):
                # Basic enrichment logic - could be expanded
                if "tag-list" in recording:
                    extra_metadata["tags"] = [t["name"] for t in recording["tag-list"]]
                    break

            return extra_metadata
        except Exception as e:
            print(f"Error enriching metadata from MusicBrainz: {e}")
            return {}
