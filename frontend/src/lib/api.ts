/**
 * Typed API client for the Forensic Vision FastAPI backend.
 * Strictly offline-capable and aligned with Phase 1 FastAPI schemas.
 */

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export const WS_BASE_URL = (
  process.env.NEXT_PUBLIC_WS_URL || "ws://127.0.0.1:8000"
).replace(/\/+$/, "");

export type CaseStatus = "created" | "running" | "paused" | "completed" | "failed";

export type ReviewStatus = "pending" | "confirmed" | "false_alarm";

export type ExecutionProvider =
  | "CPUExecutionProvider"
  | "CUDAExecutionProvider"
  | "OpenVINOExecutionProvider";

export type ReportFormat = "html" | "csv" | "json";

export interface HealthResponse {
  status: string;
  version: string;
  stage1_classes?: string[];
  stage2_active?: boolean;
  stage2_classes?: string[];
}

export interface FolderPickResponse {
  path: string | null;
}

export interface Case {
  id: number;
  name: string;
  investigator: string;
  target_path: string;
  model_path: string;
  model_sha256: string;
  stage2_active?: boolean;
  stage2_model_sha256?: string | null;
  provider: string;
  confidence_threshold: number;
  min_scan_dimension?: number;
  status: CaseStatus;
  total_files_scanned: number;
  total_flagged: number;
  created_at: string;
  completed_at: string | null;
}

export interface CaseCreatePayload {
  name: string;
  investigator: string;
  target_path: string;
  model_path?: string | null;
  provider: string;
  confidence_threshold: number;
  min_scan_dimension?: number;
}

export interface CaseUpdatePayload {
  name?: string;
  investigator?: string;
}

export interface CaseDeleteResponse {
  deleted: boolean;
  case_id: number;
}

export interface ScanStartOptions {
  video_sample_fps?: number;
}

export interface Detection {
  id: number;
  evidence_item_id: number;
  case_id: number;
  stage1_class: string;
  stage1_conf: number;
  bbox_x1: number;
  bbox_y1: number;
  bbox_x2: number;
  bbox_y2: number;
  stage2_subtype: string | null;
  stage2_conf: number | null;
  inference_ms: number;
  review_status: ReviewStatus;
  analyst_notes: string | null;
  reviewed_at: string | null;
}

export interface DetectionReviewUpdate {
  review_status: ReviewStatus;
  analyst_notes: string | null;
}

export interface ClusterReviewResponse {
  case_id: number;
  cluster_id: string;
  review_status: ReviewStatus;
  analyst_notes: string | null;
  updated_count: number;
  affected_detection_ids: number[];
  affected_evidence_item_ids: number[];
  detections: Detection[];
}

export interface GpsMetadata {
  latitude: number;
  longitude: number;
  altitude_m?: number;
}

export interface ExifMetadata {
  camera_make?: string;
  camera_model?: string;
  datetime_original?: string;
  software?: string;
  orientation?: string;
  gps?: GpsMetadata;
  archive_member_sha256?: string;
  container_kind?: string;
  container_extension?: string;
  container_extension_mismatch?: boolean;
  inference_skipped_reason?: string;
  frame_index?: number;
  frame_timestamp_ms?: number;
  [key: string]: unknown;
}

export interface EvidenceItem {
  id: number;
  case_id: number;
  source_path: string;
  archive_member: string | null;
  media_type: string;
  detected_mime: string;
  file_extension: string;
  extension_mismatch: boolean;
  sha256: string;
  dhash?: string | null;
  cluster_id?: string | null;
  cluster_size?: number;
  cluster_flagged_count?: number;
  file_size_bytes: number;
  image_width?: number | null;
  image_height?: number | null;
  has_alpha?: boolean;
  frame_timestamp_ms: number | null;
  exif_json: string | null;
  scanned_at: string;
  detections: Detection[];
}

export interface PaginatedEvidenceResponse {
  total: number;
  page: number;
  page_size: number;
  items: EvidenceItem[];
  available_stage1_classes?: string[];
}

export interface EvidenceQueryParams {
  stage1_class?: string;
  stage2_subtype?: string;
  min_conf?: number;
  review_status?: ReviewStatus;
  extension_mismatch?: boolean;
  min_dimension?: number;
  flagged_only?: boolean;
  collapse_duplicates?: boolean;
  page?: number;
  page_size?: number;
}

export interface CrossCaseMatchItem {
  case_id: number;
  case_name: string;
  case_status: string;
  evidence_item_id: number;
  source_path: string;
  archive_member: string | null;
  media_type: string;
  sha256: string;
  dhash: string | null;
  match_type: string;
  hamming_distance: number | null;
  extension_mismatch: boolean;
  detections_count: number;
  top_class: string | null;
  top_conf: number | null;
}

export interface CrossCaseMatchesResponse {
  item_id: number;
  case_id: number;
  sha256: string;
  dhash: string | null;
  total_matches: number;
  matches: CrossCaseMatchItem[];
}

export interface AuditLogEntry {
  id: number;
  case_id: number;
  event_type: string;
  details_json: string;
  created_at: string;
}

export interface ScanProgressEvent {
  case_id: number;
  status: CaseStatus | "not_found";
  total_files_scanned: number;
  total_flagged: number;
  skipped_existing: number;
  current_file: string | null;
  throughput_fps: number;
  active_provider?: string | null;
  requested_provider?: string | null;
  provider_fallback?: boolean;
  stage2_active?: boolean;
  stage2_model_sha256?: string | null;
  error: string | null;
  timestamp: string;
}

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const contentType = res.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      const data = (await res.json()) as { detail?: unknown };
      if (typeof data.detail === "string") {
        return data.detail;
      }
      if (Array.isArray(data.detail)) {
        return data.detail
          .map((item) =>
            typeof item === "object" && item !== null && "msg" in item
              ? String((item as { msg: unknown }).msg)
              : JSON.stringify(item)
          )
          .join("; ");
      }
    }
    const text = await res.text();
    if (text.trim()) {
      return text.trim();
    }
  } catch {
    // Fall through to HTTP status text
  }
  return `HTTP ${res.status} ${res.statusText || "Request failed"}`;
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  let res: Response;
  try {
    res = await fetch(url, {
      ...init,
      cache: "no-store",
      headers: {
        ...(init?.body ? { "Content-Type": "application/json" } : {}),
        ...(init?.headers ?? {}),
      },
    });
  } catch (err) {
    const msg =
      err instanceof Error ? err.message : "Network connection to backend failed";
    throw new ApiError(
      0,
      `Unable to reach FastAPI backend at ${API_BASE_URL} (${msg})`
    );
  }

  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    throw new ApiError(res.status, detail);
  }

  return (await res.json()) as T;
}

export async function getHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>("/api/health");
}

export async function pickFolder(): Promise<FolderPickResponse> {
  return apiFetch<FolderPickResponse>("/api/system/pick-folder", {
    method: "POST",
  });
}

export async function listCases(): Promise<Case[]> {
  return apiFetch<Case[]>("/api/cases");
}

export async function getCase(caseId: number): Promise<Case> {
  return apiFetch<Case>(`/api/cases/${caseId}`);
}

export async function createCase(payload: CaseCreatePayload): Promise<Case> {
  return apiFetch<Case>("/api/cases", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function updateCase(
  caseId: number,
  payload: CaseUpdatePayload
): Promise<Case> {
  return apiFetch<Case>(`/api/cases/${caseId}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export async function deleteCase(caseId: number): Promise<CaseDeleteResponse> {
  return apiFetch<CaseDeleteResponse>(`/api/cases/${caseId}`, {
    method: "DELETE",
  });
}

export async function startScan(
  caseId: number,
  options?: ScanStartOptions
): Promise<Case> {
  return apiFetch<Case>(`/api/cases/${caseId}/scan/start`, {
    method: "POST",
    body: options ? JSON.stringify(options) : undefined,
  });
}

export async function pauseScan(caseId: number): Promise<Case> {
  return apiFetch<Case>(`/api/cases/${caseId}/scan/pause`, {
    method: "POST",
  });
}

export async function resumeScan(
  caseId: number,
  options?: ScanStartOptions
): Promise<Case> {
  return apiFetch<Case>(`/api/cases/${caseId}/scan/resume`, {
    method: "POST",
    body: options ? JSON.stringify(options) : undefined,
  });
}

export async function listCaseEvidence(
  caseId: number,
  params: EvidenceQueryParams = {},
  signal?: AbortSignal
): Promise<PaginatedEvidenceResponse> {
  const search = new URLSearchParams();

  if (params.stage1_class) {
    search.set("stage1_class", params.stage1_class);
  }
  if (params.stage2_subtype) {
    search.set("stage2_subtype", params.stage2_subtype);
  }
  if (typeof params.min_conf === "number" && params.min_conf > 0) {
    search.set("min_conf", params.min_conf.toFixed(2));
  }
  if (params.review_status) {
    search.set("review_status", params.review_status);
  }
  if (typeof params.extension_mismatch === "boolean") {
    search.set("extension_mismatch", String(params.extension_mismatch));
  }
  if (typeof params.min_dimension === "number" && params.min_dimension > 0) {
    search.set("min_dimension", String(params.min_dimension));
  }
  if (typeof params.flagged_only === "boolean") {
    search.set("flagged_only", String(params.flagged_only));
  }
  if (typeof params.collapse_duplicates === "boolean") {
    search.set("collapse_duplicates", String(params.collapse_duplicates));
  }
  if (typeof params.page === "number") {
    search.set("page", String(params.page));
  }
  if (typeof params.page_size === "number") {
    search.set("page_size", String(params.page_size));
  }

  const query = search.toString();
  return apiFetch<PaginatedEvidenceResponse>(
    `/api/cases/${caseId}/evidence${query ? `?${query}` : ""}`,
    { signal }
  );
}

export function getEvidencePreviewUrl(
  itemId: number,
  options?: { maxWidth?: number; cacheBust?: string | number }
): string {
  const search = new URLSearchParams();
  if (options?.maxWidth) {
    search.set("max_width", String(options.maxWidth));
  }
  if (options?.cacheBust !== undefined) {
    search.set("v", String(options.cacheBust));
  }
  const query = search.toString();
  return `${API_BASE_URL}/api/evidence/${itemId}/preview${query ? `?${query}` : ""}`;
}

export async function reviewDetection(
  detectionId: number,
  payload: DetectionReviewUpdate
): Promise<Detection> {
  return apiFetch<Detection>(`/api/detections/${detectionId}/review`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export async function reviewCluster(
  caseId: number,
  clusterId: string,
  payload: DetectionReviewUpdate
): Promise<ClusterReviewResponse> {
  return apiFetch<ClusterReviewResponse>(
    `/api/cases/${caseId}/clusters/${encodeURIComponent(clusterId)}/review`,
    {
      method: "PATCH",
      body: JSON.stringify(payload),
    }
  );
}

export async function searchByHash(
  sha256: string
): Promise<CrossCaseMatchItem[]> {
  const q = new URLSearchParams({ sha256: sha256.trim() });
  return apiFetch<CrossCaseMatchItem[]>(`/api/search/hash?${q.toString()}`);
}

export async function searchBySimilarDhash(
  dhash: string,
  maxDistance = 6
): Promise<CrossCaseMatchItem[]> {
  const q = new URLSearchParams({
    dhash: dhash.trim(),
    max_distance: String(maxDistance),
  });
  return apiFetch<CrossCaseMatchItem[]>(`/api/search/similar?${q.toString()}`);
}

export async function getCrossCaseMatches(
  itemId: number,
  maxDistance = 6
): Promise<CrossCaseMatchesResponse> {
  const q = new URLSearchParams({ max_distance: String(maxDistance) });
  return apiFetch<CrossCaseMatchesResponse>(
    `/api/evidence/${itemId}/cross-case-matches?${q.toString()}`
  );
}

export async function listCaseAuditLogs(
  caseId: number
): Promise<AuditLogEntry[]> {
  return apiFetch<AuditLogEntry[]>(`/api/cases/${caseId}/audit-logs`);
}

export function getReportUrl(caseId: number, format: ReportFormat): string {
  return `${API_BASE_URL}/api/cases/${caseId}/report?format=${encodeURIComponent(format)}`;
}

export async function downloadCaseReport(
  caseId: number,
  format: ReportFormat
): Promise<string> {
  const url = getReportUrl(caseId, format);
  let res: Response;
  try {
    res = await fetch(url, { cache: "no-store" });
  } catch (err) {
    const msg =
      err instanceof Error ? err.message : "Network connection to backend failed";
    throw new ApiError(
      0,
      `Unable to download report from ${API_BASE_URL} (${msg})`
    );
  }

  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    throw new ApiError(res.status, detail);
  }

  const blob = await res.blob();
  const disposition = res.headers.get("content-disposition") || "";
  const filenameMatch = disposition.match(/filename="?([^";]+)"?/i);
  const filename =
    filenameMatch?.[1] || `case_${caseId}_report.${format}`;

  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 10_000);

  return filename;
}

export function getProgressWebSocketUrl(caseId: number): string {
  return `${WS_BASE_URL}/ws/cases/${caseId}/progress`;
}
