import type { Detection, EvidenceItem, ExifMetadata, ReviewStatus } from "./api";

/**
 * Format video timestamp in milliseconds to forensic notation: MM:SS.t (or HH:MM:SS.t).
 * Example: 1000 -> "00:01.0"
 */
export function formatVideoTimestamp(ms: number): string {
  const clamped = Math.max(0, Math.round(ms));
  const totalSeconds = Math.floor(clamped / 1000);
  const tenths = Math.floor((clamped % 1000) / 100);
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;

  const pad = (n: number) => String(n).padStart(2, "0");
  if (hours > 0) {
    return `${pad(hours)}:${pad(minutes)}:${pad(seconds)}.${tenths}`;
  }
  return `${pad(minutes)}:${pad(seconds)}.${tenths}`;
}

const OFFICE_CONTAINER_EXTENSIONS = new Set([
  "pptx",
  "docx",
  "xlsx",
  "pptm",
  "docm",
  "xlsm",
  "odt",
  "ods",
  "odp",
  "epub",
  "jar",
]);

function extractExtension(pathOrExt: string | null | undefined): string {
  if (!pathOrExt) return "";
  const trimmed = pathOrExt.trim().toLowerCase();
  const lastDot = trimmed.lastIndexOf(".");
  if (lastDot >= 0) {
    return trimmed.slice(lastDot + 1);
  }
  return trimmed.replace(/^\.+/, "");
}

export function getArchiveContainerExtension(item: EvidenceItem): string {
  const exif = parseExifJson(item.exif_json);
  if (typeof exif?.container_extension === "string" && exif.container_extension) {
    return extractExtension(exif.container_extension);
  }
  return extractExtension(item.source_path);
}

export function isOfficeArchiveItem(item: EvidenceItem): boolean {
  if (item.media_type !== "archive_image") return false;
  const exif = parseExifJson(item.exif_json);
  if (exif?.container_kind === "office") return true;
  return OFFICE_CONTAINER_EXTENSIONS.has(getArchiveContainerExtension(item));
}

export function isLowResOrGraphic(item: EvidenceItem): {
  flagged: boolean;
  reason: string;
} {
  const w = item.image_width ?? null;
  const h = item.image_height ?? null;
  const isSmall = (w !== null && w < 128) || (h !== null && h < 128);
  const hasAlpha = Boolean(item.has_alpha);

  if (!isSmall && !hasAlpha) {
    return { flagged: false, reason: "" };
  }

  const parts: string[] = [];
  if (w !== null && h !== null) {
    parts.push(`${w}×${h} px`);
  }
  if (isSmall) {
    parts.push("below 128px");
  }
  if (hasAlpha) {
    parts.push("alpha channel");
  }
  return {
    flagged: true,
    reason: `Low-risk non-photographic graphic indicator (${parts.join(" · ")})`,
  };
}

/**
 * Build concise media-type badge label required for forensic evidence cards.
 * - image -> "IMAGE"
 * - archive_image (OOXML/Office) -> "PPTX" / "DOCX" / "XLSX" / etc.
 * - archive_image (standard ZIP) -> "ZIP"
 * - video_frame -> "VIDEO @ 00:01.0"
 */
export function formatMediaTypeTag(item: EvidenceItem): string {
  if (item.media_type === "video_frame") {
    const ts =
      item.frame_timestamp_ms !== null
        ? formatVideoTimestamp(item.frame_timestamp_ms)
        : "00:00.0";
    return `VIDEO @ ${ts}`;
  }
  if (item.media_type === "archive_image") {
    if (isOfficeArchiveItem(item)) {
      const ext = getArchiveContainerExtension(item);
      return ext ? ext.toUpperCase() : "OFFICE";
    }
    const exif = parseExifJson(item.exif_json);
    if (exif?.container_kind === "tar") return "TAR";
    if (exif?.container_kind === "7z") return "7Z";
    return "ZIP";
  }
  if (item.media_type === "disk_image_file") {
    return "DISK";
  }
  if (item.media_type === "image") {
    return "IMAGE";
  }
  return item.media_type.toUpperCase();
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let unitIdx = 0;
  while (value >= 1024 && unitIdx < units.length - 1) {
    value /= 1024;
    unitIdx += 1;
  }
  return `${value >= 100 ? value.toFixed(0) : value.toFixed(1)} ${units[unitIdx]}`;
}

export function formatConfidence(conf: number): string {
  return `${(conf * 100).toFixed(1)}%`;
}

export function formatShortSha(sha256: string, length = 12): string {
  if (!sha256) return "—";
  return sha256.length > length ? `${sha256.slice(0, length)}…` : sha256;
}

export function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const pad = (n: number) => String(n).padStart(2, "0");
  return (
    `${date.getUTCFullYear()}-${pad(date.getUTCMonth() + 1)}-${pad(date.getUTCDate())} ` +
    `${pad(date.getUTCHours())}:${pad(date.getUTCMinutes())}:${pad(date.getUTCSeconds())} UTC`
  );
}

export function getPathBasename(rawPath: string): string {
  if (!rawPath) return "";
  const normalized = rawPath.replace(/\\/g, "/");
  const segments = normalized.split("/").filter(Boolean);
  return segments[segments.length - 1] || rawPath;
}

export function getEvidenceDisplayName(item: EvidenceItem): string {
  if (item.archive_member) {
    return getPathBasename(item.archive_member);
  }
  return getPathBasename(item.source_path);
}

export function parseExifJson(raw: string | null): ExifMetadata | null {
  if (!raw) return null;
  try {
    const parsed: unknown = JSON.parse(raw);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as ExifMetadata;
    }
    return null;
  } catch {
    return null;
  }
}

export function parseJsonSafe(raw: string): Record<string, unknown> | null {
  try {
    const parsed: unknown = JSON.parse(raw);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
    return null;
  } catch {
    return null;
  }
}

/**
 * Derive aggregate review status for an evidence item's detections.
 * Priority: confirmed > pending > false_alarm (so confirmed hits stand out,
 * and unreviewed detections remain visible until triaged).
 */
export function getAggregateReviewStatus(
  detections: Detection[]
): ReviewStatus | null {
  if (detections.length === 0) return null;
  if (detections.some((d) => d.review_status === "confirmed")) {
    return "confirmed";
  }
  if (detections.some((d) => d.review_status === "pending")) {
    return "pending";
  }
  return "false_alarm";
}

export function summarizeAuditEvent(
  eventType: string,
  details: Record<string, unknown> | null
): string {
  if (!details) return eventType;

  switch (eventType) {
    case "case_created":
      return `Case "${String(details.name ?? "")}" initialized by ${String(details.investigator ?? "unknown")} (threshold ${String(details.confidence_threshold ?? "")}, ${String(details.provider ?? "")})`;
    case "scan_started":
      return `Read-only scan started on ${String(details.target_path ?? "")} at ${String(details.video_sample_fps ?? 1)} FPS`;
    case "scan_resumed":
      return `Checkpoint scan resumed on ${String(details.target_path ?? "")}`;
    case "scan_paused":
      return `Scan paused cleanly (${String(details.total_files_scanned ?? 0)} scanned, ${String(details.total_flagged ?? 0)} flagged)`;
    case "scan_completed":
      return `Scan completed in ${String(details.elapsed_sec ?? "?")}s (${String(details.newly_processed ?? 0)} new, ${String(details.skipped_existing ?? 0)} skipped, ${String(details.total_flagged ?? 0)} flagged)`;
    case "scan_failed":
      return `Scan failed: ${String(details.error ?? "Unknown error")}`;
    case "detection_reviewed":
      return `Detection #${String(details.detection_id ?? "?")} (${String(details.stage1_class ?? "weapon")}) marked ${String(details.previous_status ?? "?")} → ${String(details.new_status ?? "?")}`;
    case "cluster_review":
      return `Bulk cluster review on ${String(details.cluster_id ?? "?")} → ${String(details.review_status ?? "?")} (${String(details.updated_count ?? 0)} detections)`;
    case "archive_safety_skip":
      return `Archive safety skip (${String(details.reason ?? "limit")}) on ${String(details.member_name ?? details.container_path ?? "")}`;
    case "disk_image_adapter_unavailable":
      return `Raw disk image skipped (${String(details.reason ?? "pytsk3 unavailable")}): ${String(details.source_path ?? "")}`;
    case "case_updated":
      return "Case metadata updated by analyst";
    case "report_exported":
      return `Exported ${String(details.format ?? "").toUpperCase()} forensic report (${String(details.evidence_items ?? 0)} evidence items)`;
    case "provider_fallback":
      return `Execution provider fallback: ${String(details.requested_provider ?? "?")} → ${String(details.active_provider ?? "?")}`;
    case "item_decode_error":
      return `Skipped undecodable artifact: ${String(details.source_path ?? "")}`;
    default:
      return eventType.replace(/_/g, " ");
  }
}
