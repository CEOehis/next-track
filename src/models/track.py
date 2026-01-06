from typing import List, Optional, Dict, Any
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
    key: int
    mode: int

class TrackMetadata(BaseModel):
    track_id: str
    title: str
    artist: str
    album: str
    year: Optional[int] = None
    genres: List[str] = Field(default_factory=list)
    duration_ms: Optional[int] = None
    popularity: Optional[int] = None

class Track(BaseModel):
    metadata: TrackMetadata
    features: Optional[AudioFeatures] = None
    
    @property
    def id(self) -> str:
        return self.metadata.track_id
