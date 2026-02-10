from pydantic import BaseModel, Field


class Preferences(BaseModel):
    diversity: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
    )
    energy_shift: float = Field(default=0.0, ge=-1.0, le=1.0)
    valence_shift: float = Field(default=0.0, ge=-1.0, le=1.0)
    genre_strictness: float = Field(default=0.5, ge=0.0, le=1.0)
    recency_bias: float = Field(default=0.0, ge=-1.0, le=1.0)
    tempo_match: float = Field(default=0.5, ge=0.0, le=1.0)
