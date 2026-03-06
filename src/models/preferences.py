from pydantic import BaseModel, Field


class Preferences(BaseModel):
    diversity: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Controls how exploratory the recommendation is. `0.0` = very safe/similar, `1.0` = highly varied.",
    )
    energy_shift: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Shifts the target energy level relative to the session average. `< 0` for calmer, `> 0` for more energetic.",
    )
    valence_shift: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Shifts the target mood (valence). `< 0` for sadder/darker, `> 0` for happier/brighter.",
    )
    genre_strictness: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Weight given to genre matching vs audio feature matching. `0.0` = pure audio/vibe match, `1.0` = strict genre matching.",
    )
    recency_bias: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Biases the release year of recommendations. `< 0` = older music, `> 0` = newer music.",
    )
    tempo_match: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="How strictly the engine tries to match the BPM of the session. Higher values enforce tighter BPM tolerances.",
    )
