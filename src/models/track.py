from typing import TypedDict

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
