# Forensic Vision — Offline Visual Triage Workstation (Frontend)

Phase 2 Next.js (App Router) + TypeScript + Tailwind CSS analyst workstation connected to the local FastAPI backend (`http://127.0.0.1:8000`).

## Features
- **Case Dashboard (`/`):** Lists all forensic cases with status pills, target paths, scanned/flagged counts, model SHA-256 previews, creation timestamps, and a **New Case** modal (with quick-fill for `backend/tests/fixtures/demo_images`, confidence threshold slider, and ONNX Runtime provider selector).
- **Live Scan Telemetry Bar (`/cases/[id]`):** Real-time WebSocket stream (`WS /ws/cases/{id}/progress`) with automatic reconnect and HTTP polling fallback, plus **Start / Pause / Resume** controls.
- **Keyboard-Driven Evidence Triage (`/cases/[id]`):** Filter bar (class, verdict, min confidence, disguised `extension_mismatch` toggle), split-pane paginated queue + Evidence Inspector (annotated preview + full-resolution zoom, copyable SHA-256, archive member / video timestamps, EXIF/GPS metadata table, analyst notes, verdict actions), and keyboard shortcuts (`C`, `F`, `J`/`→`, `K`/`←`).
- **Chain-of-Custody Audit Log & Forensic Reports:** Dedicated chronological Audit Log tab and one-click direct downloads for self-contained HTML, CSV, and JSON reports.

## Environment Configuration
Configured in `.env.local`:
```env
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
NEXT_PUBLIC_WS_URL=ws://127.0.0.1:8000
```

## Running Locally (Windows PowerShell)
Start the FastAPI backend (Terminal 1):
```powershell
cd backend
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

Start the Next.js frontend (Terminal 2):
```powershell
cd frontend
npm run dev
```
