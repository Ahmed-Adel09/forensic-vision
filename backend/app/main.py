"""FastAPI application factory and entrypoint for Forensic Vision AI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api import (
    cases_router,
    detections_router,
    evidence_router,
    reports_router,
    search_router,
    system_router,
    ws_router,
)
from app.config import Settings, get_settings
from app.db.database import DatabaseManager
from app.engine.classifier import load_stage2_classifier
from app.engine.detector import get_model_class_names
from app.engine.extractors import ArchiveSafetyLimits
from app.engine.pipeline import ScanManager


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a self-contained Forensic Vision FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db_manager = DatabaseManager(cfg.resolved_database_url())
        db_manager.init_db()
        stage2_classifier = load_stage2_classifier(
            enabled=cfg.stage2_enabled,
            model_path=cfg.stage2_model_path,
            labels_path=cfg.stage2_labels_path,
            crop_padding=cfg.stage2_crop_padding,
            provider=cfg.default_provider,
        )
        archive_limits = ArchiveSafetyLimits(
            max_member_bytes=cfg.archive_max_member_bytes,
            max_total_bytes=cfg.archive_max_total_bytes,
            max_compression_ratio=cfg.archive_max_compression_ratio,
            max_members=cfg.archive_max_members,
            max_depth=cfg.archive_max_depth,
        )
        scan_manager = ScanManager(
            db_manager=db_manager,
            default_video_sample_fps=cfg.default_video_sample_fps,
            default_nms_iou=cfg.default_nms_iou,
            stage2_classifier=stage2_classifier,
            scan_workers=cfg.scan_workers,
            scan_queue_size=cfg.scan_queue_size,
            dedup_enabled=cfg.dedup_enabled,
            dedup_hamming_threshold=cfg.dedup_hamming_threshold,
            archive_limits=archive_limits,
        )
        stage1_classes = get_model_class_names(cfg.default_model_path, "CPUExecutionProvider")
        app.state.settings = cfg
        app.state.db_manager = db_manager
        app.state.stage1_classes = stage1_classes
        app.state.stage2_classifier = stage2_classifier
        app.state.scan_manager = scan_manager
        try:
            yield
        finally:
            scan_manager.shutdown()
            db_manager.dispose()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Offline, read-only Digital Forensic Visual Triage platform powered by "
            "ONNX Runtime, SQLite WAL chain-of-custody persistence, and FastAPI."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],
    )

    @app.get("/api/health", tags=["system"])
    def health_check(request: Request) -> dict[str, Any]:
        stage1_classes = getattr(request.app.state, "stage1_classes", None)
        if not stage1_classes:
            stage1_classes = get_model_class_names(cfg.default_model_path, "CPUExecutionProvider")
        stage2_classifier = getattr(request.app.state, "stage2_classifier", None)
        stage2_active = bool(stage2_classifier.is_active) if stage2_classifier else False
        return {
            "status": "ok",
            "version": cfg.app_version,
            "stage1_classes": list(stage1_classes),
            "stage2_active": stage2_active,
            "stage2_classes": list(stage2_classifier.class_names) if stage2_active else [],
        }

    app.include_router(cases_router)
    app.include_router(evidence_router)
    app.include_router(detections_router)
    app.include_router(reports_router)
    app.include_router(search_router)
    app.include_router(system_router)
    app.include_router(ws_router)

    return app


app = create_app()
