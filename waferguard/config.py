"""Central configuration using pydantic-settings (PRD Section 6.1)."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


KNOWN_CLASSES: tuple[str, ...] = (
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Scratch",
    "none",
)
ZERO_DAY_CLASSES: tuple[str, ...] = ("Near-full", "Random")
ALL_CLASSES: tuple[str, ...] = KNOWN_CLASSES + ZERO_DAY_CLASSES

SCRAP_COST_WEIGHTS: dict[str, float] = {
    "Scratch": 5.0,
    "Donut": 4.0,
    "Edge-Ring": 3.0,
    "Center": 3.0,
    "Loc": 2.0,
    "Edge-Loc": 2.0,
    "none": 1.0,
}


class Settings(BaseSettings):
    """Application settings loaded from environment or defaults."""

    model_config = SettingsConfigDict(env_prefix="WAFERGUARD_", extra="ignore")

    root_dir: Path = Path(__file__).resolve().parent.parent
    seed: int = 2026
    map_size: int = 64
    synthetic_n_lots: int = 240
    wafers_per_lot: int = 25
    llm_provider: str = "local"
    llm_model: str = "deterministic-local"
    approval_secret: str = "samsung-waferguard-hwaseong-secret-v1"

    @property
    def data_raw_dir(self) -> Path:
        return self.root_dir / "data" / "raw"

    @property
    def data_sop_dir(self) -> Path:
        return self.root_dir / "data" / "sop"

    @property
    def data_processed_dir(self) -> Path:
        return self.root_dir / "data" / "processed"

    @property
    def configs_dir(self) -> Path:
        return self.root_dir / "configs"

    @property
    def artifacts_dir(self) -> Path:
        return self.root_dir / "artifacts"

    @property
    def eval_sets_dir(self) -> Path:
        return self.root_dir / "eval_sets"

    @property
    def reports_dir(self) -> Path:
        return self.root_dir / "reports"


def get_settings() -> Settings:
    """Return default application settings."""
    return Settings()