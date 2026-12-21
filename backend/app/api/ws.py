"""WebSocket endpoint streaming real-time scan progress telemetry."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.db.models import Case
from app.engine.pipeline import ScanManager

router = APIRouter(tags=["websocket"])


@router.websocket("/ws/cases/{case_id}/progress")
async def case_scan_progress_ws(websocket: WebSocket, case_id: int) -> None:
    """Stream live scan counts, current file, and throughput (files/sec) for a case."""
    db_manager = websocket.app.state.db_manager
    scan_manager: ScanManager = websocket.app.state.scan_manager

    with db_manager.session_scope() as session:
        if session.get(Case, case_id) is None:
            await websocket.close(code=4404, reason="Case not found")
            return

    await websocket.accept()
    loop = asyncio.get_running_loop()
    queue = scan_manager.subscribe(case_id=case_id, loop=loop)

    try:
        # Immediately emit current snapshot on connect
        await websocket.send_json(scan_manager.get_progress(case_id))

        while True:
            try:
                payload = await asyncio.wait_for(queue.get(), timeout=1.0)
                await websocket.send_json(payload)
            except asyncio.TimeoutError:
                # Emit periodic snapshot while connected so clients see steady heartbeat
                await websocket.send_json(scan_manager.get_progress(case_id))
    except WebSocketDisconnect:
        pass
    finally:
        scan_manager.unsubscribe(case_id=case_id, loop=loop, queue=queue)
