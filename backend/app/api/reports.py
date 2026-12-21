"""Forensic report export endpoints supporting CSV, JSON, and self-contained HTML."""

from __future__ import annotations

import base64
import csv
import html
import io
import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.database import get_db
from app.db.models import AuditLog, Case, EvidenceItem, utcnow
from app.engine.renderer import render_evidence_preview_jpeg

router = APIRouter(prefix="/api/cases", tags=["reports"])

CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "case_name",
    "investigator",
    "model_path",
    "model_sha256",
    "stage2_active",
    "stage2_model_sha256",
    "provider",
    "confidence_threshold",
    "evidence_item_id",
    "source_path",
    "archive_member",
    "media_type",
    "detected_mime",
    "file_extension",
    "extension_mismatch",
    "sha256",
    "file_size_bytes",
    "frame_timestamp_ms",
    "exif_json",
    "detection_id",
    "stage1_class",
    "stage1_conf",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "stage2_subtype",
    "stage2_conf",
    "inference_ms",
    "review_status",
    "analyst_notes",
    "reviewed_at",
    "scanned_at",
)


def _parse_json_safe(raw: str | None) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _build_csv_report(case: Case, items: list[EvidenceItem]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS))
    writer.writeheader()

    for item in items:
        base_row = {
            "case_id": case.id,
            "case_name": case.name,
            "investigator": case.investigator,
            "model_path": case.model_path,
            "model_sha256": case.model_sha256,
            "stage2_active": bool(case.stage2_active),
            "stage2_model_sha256": case.stage2_model_sha256 or "",
            "provider": case.provider,
            "confidence_threshold": case.confidence_threshold,
            "evidence_item_id": item.id,
            "source_path": item.source_path,
            "archive_member": item.archive_member or "",
            "media_type": item.media_type,
            "detected_mime": item.detected_mime,
            "file_extension": item.file_extension,
            "extension_mismatch": item.extension_mismatch,
            "sha256": item.sha256,
            "file_size_bytes": item.file_size_bytes,
            "frame_timestamp_ms": "" if item.frame_timestamp_ms is None else item.frame_timestamp_ms,
            "exif_json": item.exif_json or "",
            "scanned_at": item.scanned_at.isoformat() if item.scanned_at else "",
        }
        detections = sorted(item.detections, key=lambda d: d.stage1_conf, reverse=True)
        if not detections:
            writer.writerow(
                {
                    **base_row,
                    "detection_id": "",
                    "stage1_class": "",
                    "stage1_conf": "",
                    "bbox_x1": "",
                    "bbox_y1": "",
                    "bbox_x2": "",
                    "bbox_y2": "",
                    "stage2_subtype": "",
                    "stage2_conf": "",
                    "inference_ms": "",
                    "review_status": "clean",
                    "analyst_notes": "",
                    "reviewed_at": "",
                }
            )
        else:
            for det in detections:
                writer.writerow(
                    {
                        **base_row,
                        "detection_id": det.id,
                        "stage1_class": det.stage1_class,
                        "stage1_conf": round(det.stage1_conf, 6),
                        "bbox_x1": det.bbox_x1,
                        "bbox_y1": det.bbox_y1,
                        "bbox_x2": det.bbox_x2,
                        "bbox_y2": det.bbox_y2,
                        "stage2_subtype": det.stage2_subtype or "",
                        "stage2_conf": "" if det.stage2_conf is None else det.stage2_conf,
                        "inference_ms": det.inference_ms,
                        "review_status": det.review_status,
                        "analyst_notes": det.analyst_notes or "",
                        "reviewed_at": det.reviewed_at.isoformat() if det.reviewed_at else "",
                    }
                )
    return buf.getvalue()


def _build_json_report(
    case: Case, items: list[EvidenceItem], audit_logs: list[AuditLog]
) -> dict[str, Any]:
    all_detections = [det for item in items for det in item.detections]
    mismatch_count = sum(1 for item in items if item.extension_mismatch)
    status_counts = {
        "pending": sum(1 for d in all_detections if d.review_status == "pending"),
        "confirmed": sum(1 for d in all_detections if d.review_status == "confirmed"),
        "false_alarm": sum(1 for d in all_detections if d.review_status == "false_alarm"),
    }

    return {
        "generated_at_utc": utcnow().isoformat(),
        "case": {
            "id": case.id,
            "name": case.name,
            "investigator": case.investigator,
            "target_path": case.target_path,
            "model_path": case.model_path,
            "model_sha256": case.model_sha256,
            "stage2_active": bool(case.stage2_active),
            "stage2_model_sha256": case.stage2_model_sha256,
            "provider": case.provider,
            "confidence_threshold": case.confidence_threshold,
            "status": case.status,
            "total_files_scanned": case.total_files_scanned,
            "total_flagged": case.total_flagged,
            "created_at": case.created_at.isoformat() if case.created_at else None,
            "completed_at": case.completed_at.isoformat() if case.completed_at else None,
        },
        "summary": {
            "evidence_items_total": len(items),
            "flagged_items_total": sum(1 for item in items if item.detections),
            "detections_total": len(all_detections),
            "extension_mismatches_total": mismatch_count,
            "review_counts": status_counts,
        },
        "evidence_items": [
            {
                "id": item.id,
                "source_path": item.source_path,
                "archive_member": item.archive_member,
                "media_type": item.media_type,
                "detected_mime": item.detected_mime,
                "file_extension": item.file_extension,
                "extension_mismatch": item.extension_mismatch,
                "sha256": item.sha256,
                "file_size_bytes": item.file_size_bytes,
                "image_width": item.image_width,
                "image_height": item.image_height,
                "has_alpha": item.has_alpha,
                "frame_timestamp_ms": item.frame_timestamp_ms,
                "exif": _parse_json_safe(item.exif_json),
                "scanned_at": item.scanned_at.isoformat() if item.scanned_at else None,
                "detections": [
                    {
                        "id": d.id,
                        "stage1_class": d.stage1_class,
                        "stage1_conf": d.stage1_conf,
                        "bbox": [d.bbox_x1, d.bbox_y1, d.bbox_x2, d.bbox_y2],
                        "stage2_subtype": d.stage2_subtype,
                        "stage2_conf": d.stage2_conf,
                        "inference_ms": d.inference_ms,
                        "review_status": d.review_status,
                        "analyst_notes": d.analyst_notes,
                        "reviewed_at": d.reviewed_at.isoformat() if d.reviewed_at else None,
                    }
                    for d in sorted(item.detections, key=lambda x: x.stage1_conf, reverse=True)
                ],
            }
            for item in items
        ],
        "audit_logs": [
            {
                "id": log.id,
                "event_type": log.event_type,
                "details": _parse_json_safe(log.details_json),
                "created_at": log.created_at.isoformat() if log.created_at else None,
            }
            for log in audit_logs
        ],
    }


def _format_exif_html(exif_json: str | None) -> str:
    parsed = _parse_json_safe(exif_json)
    if not parsed or not isinstance(parsed, dict):
        return '<span class="muted">No EXIF / auxiliary metadata</span>'

    rows: list[str] = []
    for key, val in parsed.items():
        if key == "gps" and isinstance(val, dict):
            lat = val.get("latitude")
            lon = val.get("longitude")
            alt = val.get("altitude_m")
            gps_str = f"Lat {lat}, Lon {lon}" + (f", Alt {alt}m" if alt is not None else "")
            rows.append(
                f"<tr><th>GPS Coordinates</th><td><code>{html.escape(gps_str)}</code></td></tr>"
            )
        else:
            rows.append(
                f"<tr><th>{html.escape(str(key))}</th>"
                f"<td><code>{html.escape(str(val))}</code></td></tr>"
            )
    return f'<table class="mini-table">{"".join(rows)}</table>'


def _build_html_report(
    case: Case, items: list[EvidenceItem], audit_logs: list[AuditLog]
) -> str:
    generated_utc = utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    flagged_items = [item for item in items if item.detections]
    flagged_items.sort(
        key=lambda it: max(d.stage1_conf for d in it.detections),
        reverse=True,
    )
    all_detections = [d for item in flagged_items for d in item.detections]
    mismatch_count = sum(1 for item in items if item.extension_mismatch)
    confirmed_count = sum(1 for d in all_detections if d.review_status == "confirmed")
    false_alarm_count = sum(1 for d in all_detections if d.review_status == "false_alarm")
    pending_count = sum(1 for d in all_detections if d.review_status == "pending")

    flagged_cards_html: list[str] = []
    for item in flagged_items:
        detections = sorted(item.detections, key=lambda d: d.stage1_conf, reverse=True)
        try:
            thumb_bytes = render_evidence_preview_jpeg(
                item=item,
                detections=detections,
                max_width=480,
                jpeg_quality=82,
            )
            thumb_b64 = base64.b64encode(thumb_bytes).decode("ascii")
            thumb_html = (
                f'<img class="thumb" src="data:image/jpeg;base64,{thumb_b64}" '
                f'alt="Annotated evidence item {item.id}" />'
            )
        except Exception as exc:
            thumb_html = (
                f'<div class="thumb-error">Preview unavailable: '
                f"{html.escape(str(exc))}</div>"
            )

        badges: list[str] = [f'<span class="badge badge-type">{html.escape(item.media_type)}</span>']
        if item.extension_mismatch:
            badges.append(
                '<span class="badge badge-alert">EXTENSION MISMATCH '
                f"({html.escape(item.file_extension or 'none')} vs {html.escape(item.detected_mime)})"
                "</span>"
            )
        if item.archive_member:
            badges.append(
                f'<span class="badge badge-info">ZIP Member: {html.escape(item.archive_member)}</span>'
            )
        if item.frame_timestamp_ms is not None:
            badges.append(
                f'<span class="badge badge-info">Frame @ {item.frame_timestamp_ms} ms</span>'
            )

        det_rows = []
        for det in detections:
            status_cls = f"status-{det.review_status}"
            bbox_str = f"[{det.bbox_x1:.0f}, {det.bbox_y1:.0f}, {det.bbox_x2:.0f}, {det.bbox_y2:.0f}]"
            notes_str = html.escape(det.analyst_notes) if det.analyst_notes else "—"
            subtype_str = (
                f"{html.escape(det.stage2_subtype)} ({det.stage2_conf:.2f})"
                if det.stage2_subtype and det.stage2_conf is not None
                else "—"
            )
            det_rows.append(
                "<tr>"
                f"<td>#{det.id}</td>"
                f"<td><strong>{html.escape(det.stage1_class)}</strong></td>"
                f"<td>{det.stage1_conf:.3f}</td>"
                f"<td><code>{bbox_str}</code></td>"
                f"<td>{subtype_str}</td>"
                f"<td>{det.inference_ms:.1f} ms</td>"
                f'<td><span class="badge {status_cls}">{html.escape(det.review_status)}</span></td>'
                f"<td>{notes_str}</td>"
                "</tr>"
            )

        flagged_cards_html.append(
            '<article class="card">'
            f'<div class="card-media">{thumb_html}</div>'
            '<div class="card-body">'
            f'<div class="card-header"><h3>Evidence #{item.id}</h3>'
            f'<div class="badges">{"".join(badges)}</div></div>'
            f'<p class="path"><strong>Source:</strong> <code>{html.escape(item.source_path)}</code></p>'
            f'<p class="hash"><strong>SHA-256:</strong> <code>{html.escape(item.sha256)}</code> '
            f'({item.file_size_bytes:,} bytes | MIME: <code>{html.escape(item.detected_mime)}</code>)</p>'
            '<div class="det-wrap"><table class="data-table">'
            "<thead><tr><th>ID</th><th>Class</th><th>Conf</th><th>BBox (xyxy)</th>"
            "<th>Stage 2</th><th>Latency</th><th>Verdict</th><th>Analyst Notes</th></tr></thead>"
            f'<tbody>{"".join(det_rows)}</tbody></table></div>'
            '<div class="exif-wrap"><h4>EXIF / Forensic Metadata</h4>'
            f"{_format_exif_html(item.exif_json)}</div>"
            "</div></article>"
        )

    if not flagged_cards_html:
        flagged_section = (
            '<p class="empty-note">No evidence items exceeded the configured confidence threshold.</p>'
        )
    else:
        flagged_section = "".join(flagged_cards_html)

    inventory_rows = []
    for item in items:
        det_summary = (
            ", ".join(f"{d.stage1_class} ({d.stage1_conf:.2f})" for d in item.detections)
            if item.detections
            else "clean"
        )
        mismatch_str = "YES" if item.extension_mismatch else "no"
        inventory_rows.append(
            "<tr>"
            f"<td>{item.id}</td>"
            f"<td><code>{html.escape(item.source_path)}</code>"
            + (
                f"<br/><span class='muted'>member: {html.escape(item.archive_member)}</span>"
                if item.archive_member
                else ""
            )
            + (
                f"<br/><span class='muted'>frame: {item.frame_timestamp_ms} ms</span>"
                if item.frame_timestamp_ms is not None
                else ""
            )
            + "</td>"
            f"<td>{html.escape(item.media_type)}</td>"
            f"<td><code>{html.escape(item.detected_mime)}</code></td>"
            f"<td>{html.escape(item.file_extension or '—')}</td>"
            f'<td class="{"alert-text" if item.extension_mismatch else ""}">{mismatch_str}</td>'
            f"<td><code class='sha'>{html.escape(item.sha256)}</code></td>"
            f"<td>{html.escape(det_summary)}</td>"
            "</tr>"
        )

    audit_rows = [
        "<tr>"
        f"<td>{log.id}</td>"
        f"<td>{html.escape(log.created_at.isoformat() if log.created_at else '')}</td>"
        f"<td><code>{html.escape(log.event_type)}</code></td>"
        f"<td><code class='audit-json'>{html.escape(log.details_json)}</code></td>"
        "</tr>"
        for log in audit_logs
    ]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Forensic Vision Triage Report — Case #{case.id}: {html.escape(case.name)}</title>
<style>
  :root {{
    --bg: #0f172a; --surface: #1e293b; --surface-2: #0b1220; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --danger: #ef4444; --warn: #f97316; --ok: #22c55e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; }}
  header {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 20px 24px; margin-bottom: 20px;
  }}
  h1 {{ margin: 0 0 6px; font-size: 1.6rem; color: #f8fafc; }}
  h2 {{ margin: 28px 0 12px; font-size: 1.2rem; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  h3 {{ margin: 0; font-size: 1.05rem; }}
  h4 {{ margin: 12px 0 6px; font-size: 0.9rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .subtitle {{ color: var(--muted); font-size: 0.9rem; margin: 0 0 14px; }}
  .meta-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 10px; background: var(--surface-2); border: 1px solid var(--border);
    border-radius: 8px; padding: 14px; font-size: 0.88rem;
  }}
  .meta-grid strong {{ color: var(--muted); display: block; font-size: 0.76rem; text-transform: uppercase; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.84em; background: rgba(15, 23, 42, 0.75);
    padding: 2px 5px; border-radius: 4px; word-break: break-all;
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px; margin: 18px 0;
  }}
  .kpi {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 8px; padding: 14px; text-align: center;
  }}
  .kpi .val {{ font-size: 1.55rem; font-weight: 700; color: #f8fafc; }}
  .kpi .lbl {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; }}
  .card {{
    display: grid; grid-template-columns: minmax(260px, 380px) 1fr; gap: 18px;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px; margin-bottom: 16px;
  }}
  @media (max-width: 860px) {{ .card {{ grid-template-columns: 1fr; }} }}
  .thumb {{
    width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--border);
    background: #000; display: block;
  }}
  .thumb-error {{
    padding: 20px; border: 1px dashed var(--danger); border-radius: 6px;
    color: var(--danger); font-size: 0.85rem;
  }}
  .card-header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 0.75rem; font-weight: 600;
  }}
  .badge-type {{ background: #1d4ed8; color: #eff6ff; }}
  .badge-info {{ background: #0f766e; color: #f0fdfa; }}
  .badge-alert {{ background: #b91c1c; color: #fef2f2; }}
  .status-pending {{ background: #475569; color: #f8fafc; }}
  .status-confirmed {{ background: #15803d; color: #f0fdf4; }}
  .status-false_alarm {{ background: #9a3412; color: #fff7ed; }}
  .path, .hash {{ margin: 4px 0; font-size: 0.86rem; }}
  .data-table, .mini-table {{
    width: 100%; border-collapse: collapse; font-size: 0.82rem; margin-top: 8px;
    background: var(--surface-2); border: 1px solid var(--border);
  }}
  .data-table th, .data-table td, .mini-table th, .mini-table td {{
    border: 1px solid var(--border); padding: 6px 8px; text-align: left; vertical-align: top;
  }}
  .data-table th, .mini-table th {{ background: #162235; color: #cbd5e1; }}
  .alert-text {{ color: #fca5a5; font-weight: 700; }}
  .muted {{ color: var(--muted); font-size: 0.82rem; }}
  .sha {{ font-size: 0.75rem; }}
  .audit-json {{ font-size: 0.76rem; }}
  .empty-note {{ padding: 16px; background: var(--surface); border-radius: 8px; color: var(--muted); }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>Forensic Vision AI — Offline Visual Triage Report</h1>
    <p class="subtitle">Generated {html.escape(generated_utc)} &middot; Read-Only Chain-of-Custody Record</p>
    <div class="meta-grid">
      <div><strong>Case</strong>#{case.id} — {html.escape(case.name)}</div>
      <div><strong>Investigator</strong>{html.escape(case.investigator)}</div>
      <div><strong>Status</strong>{html.escape(case.status)}</div>
      <div><strong>Target Evidence Path</strong><code>{html.escape(case.target_path)}</code></div>
      <div><strong>Stage 1 ONNX Model</strong><code>{html.escape(case.model_path)}</code></div>
      <div><strong>Model SHA-256</strong><code>{html.escape(case.model_sha256)}</code></div>
      <div><strong>Stage 2 Classifier</strong>{"Active" if case.stage2_active else "Inactive (Stage 1 only)"}</div>
      <div><strong>Stage 2 Model SHA-256</strong><code>{html.escape(case.stage2_model_sha256) if case.stage2_model_sha256 else "—"}</code></div>
      <div><strong>Execution Provider</strong><code>{html.escape(case.provider)}</code></div>
      <div><strong>Confidence Threshold</strong><code>{case.confidence_threshold:.2f}</code></div>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi"><div class="val">{len(items)}</div><div class="lbl">Evidence Items Scanned</div></div>
    <div class="kpi"><div class="val">{len(flagged_items)}</div><div class="lbl">Flagged Items</div></div>
    <div class="kpi"><div class="val">{len(all_detections)}</div><div class="lbl">Total Detections</div></div>
    <div class="kpi"><div class="val">{mismatch_count}</div><div class="lbl">Extension Mismatches</div></div>
    <div class="kpi"><div class="val">{confirmed_count}</div><div class="lbl">Confirmed</div></div>
    <div class="kpi"><div class="val">{false_alarm_count}</div><div class="lbl">False Alarms</div></div>
    <div class="kpi"><div class="val">{pending_count}</div><div class="lbl">Pending Review</div></div>
  </section>

  <h2>Flagged Evidence Candidates ({len(flagged_items)})</h2>
  {flagged_section}

  <h2>Complete Evidence Chain-of-Custody Inventory ({len(items)})</h2>
  <table class="data-table">
    <thead>
      <tr>
        <th>ID</th><th>Source Path</th><th>Type</th><th>Detected MIME</th>
        <th>Ext</th><th>Mismatch</th><th>SHA-256</th><th>Detections</th>
      </tr>
    </thead>
    <tbody>
      {"".join(inventory_rows)}
    </tbody>
  </table>

  <h2>Audit Log Trail ({len(audit_logs)})</h2>
  <table class="data-table">
    <thead>
      <tr><th>ID</th><th>Timestamp (UTC)</th><th>Event</th><th>Details</th></tr>
    </thead>
    <tbody>
      {"".join(audit_rows)}
    </tbody>
  </table>
</div>
</body>
</html>
"""


@router.get("/{case_id}/report")
def export_case_report(
    case_id: int,
    format: Literal["csv", "json", "html"] = Query(default="json"),
    db: Session = Depends(get_db),
) -> Response:
    """Export a forensic case report in CSV, JSON, or self-contained HTML format."""
    case = db.get(Case, case_id)
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    items_stmt = (
        select(EvidenceItem)
        .options(selectinload(EvidenceItem.detections))
        .where(EvidenceItem.case_id == case_id)
        .order_by(EvidenceItem.id.asc())
    )
    items = list(db.scalars(items_stmt).all())

    logs_stmt = (
        select(AuditLog)
        .where(AuditLog.case_id == case_id)
        .order_by(AuditLog.created_at.asc(), AuditLog.id.asc())
    )
    audit_logs = list(db.scalars(logs_stmt).all())

    export_log = AuditLog(
        case_id=case_id,
        event_type="report_exported",
        details_json=json.dumps({"format": format, "evidence_items": len(items)}),
        created_at=utcnow(),
    )
    db.add(export_log)
    db.commit()
    db.refresh(export_log)
    audit_logs.append(export_log)

    if format == "csv":
        csv_text = _build_csv_report(case, items)
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="case_{case_id}_report.csv"'
            },
        )

    if format == "html":
        html_text = _build_html_report(case, items, audit_logs)
        return Response(
            content=html_text,
            media_type="text/html; charset=utf-8",
            headers={
                "Content-Disposition": f'inline; filename="case_{case_id}_report.html"'
            },
        )

    return JSONResponse(content=_build_json_report(case, items, audit_logs))
