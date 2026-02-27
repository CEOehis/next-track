from typing import Any, TypedDict

from pydantic import BaseModel, Field


class AudioFeatures(BaseModel):
    tempo: float
    energy: float
    valence: float
    danceability: float
    acousticness: float
    instrumentalness: float
    liveness: float
    speechiness: float
    loudness: float
    key: int | None = None
    mode: int | None = None


class TrackMetadata(BaseModel):
    track_id: str
    title: str
    artist: str
    artist_id: str
    album: str
    year: int | None = None
    genres: list[str] = Field(default_factory=list)
    duration_ms: int | None = None
    popularity: int | None = None
    isrc: str | None = None
    album_art_url: str | int | None = None


class Track(BaseModel):
    metadata: TrackMetadata | None = None
    features: AudioFeatures | None = None

    @property
    def id(self) -> str | None:
        return self.metadata.track_id if self.metadata else None


class SessionProfile(TypedDict):
    """Aggregated session profile from listening history."""

    features_vector: Any  # np.ndarray | None (avoid numpy import in models)
    raw_features: AudioFeatures | None
    genres: set[str]
    artists: set[str]
    avg_year: float | None
    avg_popularity: float | None


class CandidateMetadata(BaseModel):
    """Metadata for a recommendation candidate."""

    track_id: str
    title: str | None
    artist: str | None
    album: str | None
    year: int | None
    popularity: int | None
    genres: list[str] = Field(default_factory=list)

    @classmethod
    def from_spotify(
        cls, track_id: str, spotify_meta: TrackMetadata
    ) -> "CandidateMetadata":
        return cls(
            track_id=track_id,
            title=spotify_meta.title,
            artist=spotify_meta.artist,
            album=spotify_meta.album,
            year=spotify_meta.year,
            popularity=spotify_meta.popularity,
            genres=spotify_meta.genres,
        )

    @classmethod
    def from_reccobeats(
        cls, track_id: str, track: dict[str, Any]
    ) -> "CandidateMetadata":
        return cls(
            track_id=track_id,
            title=track.get("trackTitle"),
            artist=(
                track.get("artists", [{}])[0].get("name")
                if track.get("artists")
                else None
            ),
            album=None,
            year=None,
            popularity=track.get("popularity"),
            genres=[],
        )


# Spotify


class TrackAlbum(TypedDict):
    id: str
    name: str
    release_date: str
    images: list[dict[str, str | int]]


class TrackArtist(TypedDict):
    id: str
    name: str


class SpotifyTrack(TypedDict):
    id: str
    name: str
    artists: list[TrackArtist]
    album: TrackAlbum
    duration_ms: int
    popularity: int
    external_ids: dict[str, str]


class SpotifyArtist(TypedDict):
    id: str
    name: str
    genres: list[str]
    popularity: int
