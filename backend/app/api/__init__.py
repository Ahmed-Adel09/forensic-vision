"""FastAPI routers for forensic case control, evidence triage, reviews, reports, and WebSockets."""

from app.api.cases import router as cases_router
from app.api.detections import router as detections_router
from app.api.evidence import router as evidence_router
from app.api.reports import router as reports_router
from app.api.search import router as search_router
from app.api.system import router as system_router
from app.api.ws import router as ws_router

__all__ = [
    "cases_router",
    "detections_router",
    "evidence_router",
    "reports_router",
    "search_router",
    "system_router",
    "ws_router",
]
