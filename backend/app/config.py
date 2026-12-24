"""Application configuration for the Forensic Vision backend."""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Runtime settings loadable from environment variables or defaults."""

    model_config = SettingsConfigDict(
        env_prefix="FORENSIC_VISION_",
        env_file=".env",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = "Forensic Vision AI — Visual Triage API"
    app_version: str = "1.1.0"

    cases_dir: Path = Field(default_factory=lambda: REPO_ROOT / "cases")
    database_url: str | None = None

    default_model_path: Path = Field(
        default_factory=lambda: REPO_ROOT / "models" / "stage1" / "best.onnx"
    )
    default_provider: str = "CPUExecutionProvider"
    default_confidence_threshold: float = 0.35
    default_nms_iou: float = 0.45
    default_video_sample_fps: float = 1.0

    # Producer-consumer scan pipeline concurrency & memory bounds
    scan_workers: int = Field(
        default=3,
        ge=1,
        le=16,
        validation_alias=AliasChoices("SCAN_WORKERS", "FORENSIC_VISION_SCAN_WORKERS"),
    )
    scan_queue_size: int = Field(
        default=16,
        ge=2,
        le=256,
        validation_alias=AliasChoices("SCAN_QUEUE_SIZE", "FORENSIC_VISION_SCAN_QUEUE_SIZE"),
    )
    min_scan_dimension: int = Field(
        default=0,
        ge=0,
        le=4096,
        validation_alias=AliasChoices(
            "MIN_SCAN_DIMENSION", "FORENSIC_VISION_MIN_SCAN_DIMENSION"
        ),
    )

    # Optional Stage 2 fine-grained weapon sub-type classifier
    stage2_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("STAGE2_ENABLED", "FORENSIC_VISION_STAGE2_ENABLED"),
    )
    stage2_model_path: Path = Field(
        default_factory=lambda: REPO_ROOT / "models" / "stage2" / "best.onnx",
        validation_alias=AliasChoices("STAGE2_MODEL_PATH", "FORENSIC_VISION_STAGE2_MODEL_PATH"),
    )
    stage2_labels_path: Path = Field(
        default_factory=lambda: REPO_ROOT / "models" / "stage2" / "labels.json",
        validation_alias=AliasChoices(
            "STAGE2_LABELS_PATH", "FORENSIC_VISION_STAGE2_LABELS_PATH"
        ),
    )
    stage2_crop_padding: float = Field(
        default=0.10,
        ge=0.0,
        le=0.50,
        validation_alias=AliasChoices(
            "STAGE2_CROP_PADDING", "FORENSIC_VISION_STAGE2_CROP_PADDING"
        ),
    )

    # Phase 3C: Perceptual dHash burst deduplication
    dedup_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("DEDUP_ENABLED", "FORENSIC_VISION_DEDUP_ENABLED"),
    )
    dedup_hamming_threshold: int = Field(
        default=6,
        ge=0,
        le=64,
        validation_alias=AliasChoices(
            "DEDUP_HAMMING_THRESHOLD", "FORENSIC_VISION_DEDUP_HAMMING_THRESHOLD"
        ),
    )

    # Phase 3C: Archive & container zip-bomb / resource safety caps
    archive_max_member_bytes: int = Field(
        default=50 * 1024 * 1024,
        ge=1024,
        validation_alias=AliasChoices(
            "ARCHIVE_MAX_MEMBER_BYTES", "FORENSIC_VISION_ARCHIVE_MAX_MEMBER_BYTES"
        ),
    )
    archive_max_total_bytes: int = Field(
        default=500 * 1024 * 1024,
        ge=1024,
        validation_alias=AliasChoices(
            "ARCHIVE_MAX_TOTAL_BYTES", "FORENSIC_VISION_ARCHIVE_MAX_TOTAL_BYTES"
        ),
    )
    archive_max_compression_ratio: float = Field(
        default=100.0,
        ge=1.0,
        validation_alias=AliasChoices(
            "ARCHIVE_MAX_COMPRESSION_RATIO", "FORENSIC_VISION_ARCHIVE_MAX_COMPRESSION_RATIO"
        ),
    )
    archive_max_members: int = Field(
        default=5000,
        ge=1,
        validation_alias=AliasChoices(
            "ARCHIVE_MAX_MEMBERS", "FORENSIC_VISION_ARCHIVE_MAX_MEMBERS"
        ),
    )
    archive_max_depth: int = Field(
        default=2,
        ge=1,
        le=8,
        validation_alias=AliasChoices(
            "ARCHIVE_MAX_DEPTH", "FORENSIC_VISION_ARCHIVE_MAX_DEPTH"
        ),
    )

    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    def resolved_database_url(self) -> str:
        """Return explicit DATABASE_URL or default SQLite path under cases/."""
        if self.database_url:
            return self.database_url
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        db_file = (self.cases_dir / "forensic_vision.db").resolve()
        return f"sqlite:///{db_file.as_posix()}"


def get_settings() -> Settings:
    """Create a Settings instance reflecting the current environment."""
    return Settings()
