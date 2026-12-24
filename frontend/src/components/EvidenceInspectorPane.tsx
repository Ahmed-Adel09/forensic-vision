"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  Archive,
  Camera,
  Check,
  CheckCircle2,
  Clock,
  Copy as CopyIcon,
  ExternalLink,
  FileCode2,
  Film,
  Fingerprint,
  FolderOpen,
  ImageOff,
  Link2,
  Loader2,
  MapPin,
  Maximize2,
  RotateCcw,
  Save,
  X,
  XCircle,
} from "lucide-react";
import {
  getCrossCaseMatches,
  getEvidencePreviewUrl,
  type CrossCaseMatchItem,
  type Detection,
  type EvidenceItem,
  type ReviewStatus,
} from "@/lib/api";
import {
  formatBytes,
  formatConfidence,
  formatTimestamp,
  formatVideoTimestamp,
  getPathBasename,
  isOfficeArchiveItem,
  parseExifJson,
} from "@/lib/format";
import { CopyButton } from "./CopyButton";
import {
  ClassBadge,
  ClusterCountBadge,
  ExtensionMismatchBadge,
  formatStage1ClassLabel,
  LowResGraphicBadge,
  MediaTypeBadge,
  ReviewStatusBadge,
  ReviewStatusDot,
  Stage2SubtypeBadge,
} from "./StatusBadges";

interface EvidenceInspectorPaneProps {
  item: EvidenceItem | null;
  stage2Active?: boolean;
  selectedDetectionId: number | null;
  onSelectDetection: (detectionId: number) => void;
  previewVersion?: number;
  notesDraft: string;
  onNotesDraftChange: (value: string) => void;
  submittingReview: boolean;
  reviewFeedback: string | null;
  reviewError: string | null;
  onSubmitReview: (status: ReviewStatus) => void;
  onSubmitClusterReview?: (status: ReviewStatus) => void;
  onLightboxChange?: (open: boolean) => void;
}

export function EvidenceInspectorPane({
  item,
  stage2Active = false,
  selectedDetectionId,
  onSelectDetection,
  previewVersion,
  notesDraft,
  onNotesDraftChange,
  submittingReview,
  reviewFeedback,
  reviewError,
  onSubmitReview,
  onSubmitClusterReview,
  onLightboxChange,
}: EvidenceInspectorPaneProps) {
  const [imageError, setImageError] = useState(false);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const [crossMatches, setCrossMatches] = useState<CrossCaseMatchItem[]>([]);
  const [crossMatchesOpen, setCrossMatchesOpen] = useState(false);

  const setLightbox = (open: boolean) => {
    setLightboxOpen(open);
    onLightboxChange?.(open);
  };

  useEffect(() => {
    setImageError(false);
    setLightbox(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [item?.id, previewVersion]);

  useEffect(() => {
    setCrossMatches([]);
    setCrossMatchesOpen(false);
    if (!item?.id) return;
    let cancelled = false;
    getCrossCaseMatches(item.id)
      .then((res) => {
        if (!cancelled) {
          setCrossMatches(res.matches);
        }
      })
      .catch(() => {
        if (!cancelled) setCrossMatches([]);
      });
    return () => {
      cancelled = true;
    };
  }, [item?.id]);

  useEffect(() => {
    if (!lightboxOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setLightbox(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lightboxOpen]);

  const activeDetection: Detection | null = useMemo(() => {
    if (!item || item.detections.length === 0) return null;
    return (
      item.detections.find((d) => d.id === selectedDetectionId) ||
      item.detections[0]
    );
  }, [item, selectedDetectionId]);

  const parsedExif = useMemo(
    () => (item ? parseExifJson(item.exif_json) : null),
    [item]
  );

  const exifRows = useMemo(() => {
    if (!parsedExif) return [];
    const rows: {
      key: string;
      label: string;
      value: string;
      copyValue?: string;
      isGps?: boolean;
    }[] = [];

    const cameraParts = [parsedExif.camera_make, parsedExif.camera_model]
      .filter((v): v is string => typeof v === "string" && v.trim().length > 0)
      .join(" ");
    if (cameraParts) {
      rows.push({
        key: "camera",
        label: "Camera",
        value: cameraParts,
      });
    }
    if (parsedExif.datetime_original) {
      rows.push({
        key: "datetime_original",
        label: "Capture Timestamp",
        value: String(parsedExif.datetime_original),
      });
    }
    if (parsedExif.gps) {
      const { latitude, longitude, altitude_m } = parsedExif.gps;
      const coordStr = `${latitude.toFixed(6)}, ${longitude.toFixed(6)}`;
      const fullStr =
        altitude_m !== undefined
          ? `${coordStr} (Alt ${altitude_m} m)`
          : coordStr;
      rows.push({
        key: "gps",
        label: "GPS Coordinates",
        value: fullStr,
        copyValue: coordStr,
        isGps: true,
      });
    }
    if (parsedExif.software) {
      rows.push({
        key: "software",
        label: "Software",
        value: String(parsedExif.software),
      });
    }
    if (parsedExif.orientation) {
      rows.push({
        key: "orientation",
        label: "Orientation",
        value: String(parsedExif.orientation),
      });
    }
    if (parsedExif.archive_member_sha256) {
      rows.push({
        key: "archive_member_sha256",
        label: "Member SHA-256",
        value: String(parsedExif.archive_member_sha256),
        copyValue: String(parsedExif.archive_member_sha256),
      });
    }
    if (parsedExif.container_kind || parsedExif.container_extension) {
      rows.push({
        key: "container_info",
        label: "Container",
        value: `${parsedExif.container_kind === "office" ? "Office / OOXML" : "ZIP Archive"} (${String(parsedExif.container_extension || ".zip")})`,
      });
    }
    if (typeof parsedExif.frame_index === "number") {
      rows.push({
        key: "frame_index",
        label: "Video Frame Index",
        value: `#${parsedExif.frame_index}`,
      });
    }

    const handled = new Set([
      "camera_make",
      "camera_model",
      "datetime_original",
      "gps",
      "software",
      "orientation",
      "archive_member_sha256",
      "container_kind",
      "container_extension",
      "container_extension_mismatch",
      "frame_index",
      "frame_timestamp_ms",
    ]);

    for (const [k, v] of Object.entries(parsedExif)) {
      if (handled.has(k) || v === null || v === undefined) continue;
      rows.push({
        key: k,
        label: k.replace(/_/g, " "),
        value: typeof v === "object" ? JSON.stringify(v) : String(v),
      });
    }

    return rows;
  }, [parsedExif]);

  if (!item) {
    return (
      <section className="flex h-full flex-col items-center justify-center gap-3 bg-[#090b0f] p-8 text-center">
        <div className="flex h-12 w-12 items-center justify-center rounded-full border border-zinc-800 bg-zinc-900/80 text-zinc-500">
          <Fingerprint className="h-6 w-6" />
        </div>
        <div>
          <h3 className="text-sm font-semibold text-zinc-200">
            Evidence Inspector Ready
          </h3>
          <p className="mt-1 max-w-sm text-xs text-zinc-500">
            Select an artifact from the queue on the left (or press{" "}
            <kbd className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
              J
            </kbd>{" "}
            /{" "}
            <kbd className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
              →
            </kbd>
            ) to inspect annotated bounding boxes, SHA-256 digests, EXIF/GPS
            metadata, and record analyst verdicts.
          </p>
        </div>
      </section>
    );
  }

  const previewUrl = getEvidencePreviewUrl(item.id, {
    maxWidth: 1400,
    cacheBust: previewVersion,
  });
  const fullPreviewUrl = getEvidencePreviewUrl(item.id, {
    cacheBust: previewVersion,
  });

  const notesChanged =
    activeDetection !== null &&
    (notesDraft.trim() || "") !== (activeDetection.analyst_notes?.trim() || "");

  return (
    <section className="flex h-full min-h-0 flex-col overflow-y-auto bg-[#090b0f]">
      {/* Top Artifact Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800/90 bg-[#0d1118] px-4 py-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-xs font-bold text-zinc-100">
            Evidence #{item.id}
          </span>
          <MediaTypeBadge item={item} />
          <ClusterCountBadge clusterSize={item.cluster_size} />
          <LowResGraphicBadge item={item} />
          {item.extension_mismatch && (
            <ExtensionMismatchBadge
              fileExtension={item.file_extension}
              detectedMime={item.detected_mime}
            />
          )}
          {crossMatches.length > 0 && (
            <button
              type="button"
              onClick={() => setCrossMatchesOpen((prev) => !prev)}
              title="This SHA-256 or perceptual dHash appears in another forensic case"
              className="inline-flex items-center gap-1 rounded border border-amber-400/80 bg-amber-500/20 px-2 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider text-amber-200 transition hover:bg-amber-500/30"
            >
              <Link2 className="h-3 w-3 text-amber-300" />
              CROSS-CASE MATCH ({crossMatches.length})
            </button>
          )}
        </div>

        <div className="flex items-center gap-2 font-mono text-[11px] text-zinc-400">
          <span>{item.detected_mime}</span>
          <span>·</span>
          <span>{formatBytes(item.file_size_bytes)}</span>
          <button
            type="button"
            onClick={() => setLightbox(true)}
            disabled={imageError}
            title="Inspect full-resolution annotated image"
            className="ml-1 inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-[10px] text-zinc-300 transition hover:border-sky-500/60 hover:bg-zinc-800 hover:text-sky-200 disabled:opacity-40"
          >
            <Maximize2 className="h-3 w-3" />
            Zoom
          </button>
        </div>
      </div>

      {/* Expandable Cross-Case Intelligence Matches Drawer */}
      {crossMatchesOpen && crossMatches.length > 0 && (
        <div className="border-b border-amber-500/35 bg-amber-950/30 px-4 py-2.5 text-xs">
          <div className="mb-2 flex items-center justify-between">
            <span className="flex items-center gap-1.5 font-mono text-[11px] font-bold uppercase tracking-wider text-amber-200">
              <Link2 className="h-3.5 w-3.5 text-amber-400" />
              Cross-Case Hash &amp; Similarity Intelligence ({crossMatches.length} match
              {crossMatches.length === 1 ? "" : "es"})
            </span>
            <button
              type="button"
              onClick={() => setCrossMatchesOpen(false)}
              className="rounded p-0.5 text-amber-300 hover:bg-amber-900/50"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="space-y-1.5">
            {crossMatches.map((m) => (
              <div
                key={`${m.case_id}-${m.evidence_item_id}`}
                className="flex flex-wrap items-center justify-between gap-2 rounded border border-amber-500/25 bg-[#0c1018] px-3 py-1.5 font-mono text-[11px]"
              >
                <div className="flex min-w-0 flex-wrap items-center gap-2">
                  <span className="font-semibold text-amber-200">
                    Case #{m.case_id}: {m.case_name}
                  </span>
                  <span
                    className={`rounded border px-1.5 py-0.5 text-[9px] font-bold uppercase ${
                      m.match_type === "exact_sha256"
                        ? "border-red-500/50 bg-red-500/15 text-red-300"
                        : "border-cyan-500/45 bg-cyan-500/15 text-cyan-200"
                    }`}
                  >
                    {m.match_type === "exact_sha256"
                      ? "EXACT SHA-256"
                      : `dHash Δ=${m.hamming_distance ?? "?"}`}
                  </span>
                  <code className="truncate text-[10px] text-zinc-400">
                    {m.archive_member || getPathBasename(m.source_path)}
                  </code>
                </div>
                <Link
                  href={`/cases/${m.case_id}`}
                  className="inline-flex items-center gap-1 rounded border border-sky-500/40 bg-sky-500/10 px-2 py-0.5 text-[10px] font-semibold text-sky-300 transition hover:bg-sky-500/20"
                >
                  Open Case
                  <ExternalLink className="h-2.5 w-2.5" />
                </Link>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 p-4 xl:grid-cols-12">
        {/* Left/Top Column: Annotated Image Stage + Review Verdict Controls */}
        <div className="flex flex-col gap-4 xl:col-span-7">
          {/* Extension Mismatch Alert Banner (Member / File Level) */}
          {item.extension_mismatch && (
            <div className="flex items-start gap-2.5 rounded-md border border-red-500/60 bg-red-950/55 px-3.5 py-2.5 text-xs text-red-100">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
              <div>
                <p className="font-mono text-[11px] font-bold uppercase tracking-wider text-red-200">
                  Disguised {item.archive_member ? "Archive Member" : "File"}{" "}
                  Detected — Extension Mismatch
                </p>
                <p className="mt-0.5 text-[11px] text-red-200/90">
                  {item.archive_member ? "Archive member" : "File"} extension{" "}
                  <code className="rounded bg-red-950 px-1 py-0.5 font-mono text-red-100">
                    {item.file_extension || "(none)"}
                  </code>{" "}
                  contradicts magic-byte header{" "}
                  <code className="rounded bg-red-950 px-1 py-0.5 font-mono text-red-100">
                    {item.detected_mime}
                  </code>
                  .
                </p>
              </div>
            </div>
          )}

          {/* Outer Container Extension Mismatch Notice (Distinct from Member Mismatch) */}
          {parsedExif?.container_extension_mismatch === true && (
            <div className="flex items-start gap-2.5 rounded-md border border-amber-500/60 bg-amber-950/45 px-3.5 py-2.5 text-xs text-amber-100">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <div>
                <p className="font-mono text-[11px] font-bold uppercase tracking-wider text-amber-200">
                  Disguised Archive Container — Container Extension Mismatch
                </p>
                <p className="mt-0.5 text-[11px] text-amber-100/90">
                  Outer container{" "}
                  <code className="rounded bg-amber-950 px-1 py-0.5 font-mono text-amber-100">
                    {getPathBasename(item.source_path)}
                  </code>{" "}
                  (extension{" "}
                  <code className="rounded bg-amber-950 px-1 py-0.5 font-mono text-amber-100">
                    {parsedExif.container_extension || "(none)"}
                  </code>
                  ) carries{" "}
                  <code className="rounded bg-amber-950 px-1 py-0.5 font-mono text-amber-100">
                    application/zip
                  </code>{" "}
                  magic bytes.
                  {!item.extension_mismatch &&
                    " Extracted member itself matches its detected MIME type."}
                </p>
              </div>
            </div>
          )}

          {/* Large Annotated Image Stage */}
          <div className="forensic-stage-bg relative flex min-h-[300px] items-center justify-center overflow-hidden rounded-md border border-zinc-800">
            {imageError ? (
              <div className="flex flex-col items-center gap-2 p-8 text-center text-xs text-zinc-500">
                <ImageOff className="h-8 w-8 text-zinc-600" />
                <span className="font-mono">
                  Unable to render read-only annotated preview
                </span>
              </div>
            ) : (
              <img
                src={previewUrl}
                alt={`Annotated forensic evidence #${item.id}`}
                onClick={() => setLightbox(true)}
                onError={() => setImageError(true)}
                className="max-h-[400px] w-full cursor-zoom-in object-contain"
              />
            )}
          </div>

          {/* Human-in-the-Loop Analyst Verdict Panel */}
          <div className="rounded-md border border-zinc-800/90 bg-[#0e121a] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 pb-2.5">
              <h3 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
                Analyst Triage Verdict
              </h3>
              {activeDetection && (
                <ReviewStatusBadge status={activeDetection.review_status} />
              )}
            </div>

            {item.detections.length === 0 || !activeDetection ? (
              <p className="mt-3 text-xs text-zinc-500">
                This evidence item has zero Stage 1 weapon detections above the
                case confidence threshold.
              </p>
            ) : (
              <div className="mt-3 space-y-3">
                {/* Multi-detection switcher when > 1 detections exist on the same artifact */}
                {item.detections.length > 1 && (
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-mono text-[10px] uppercase text-zinc-500">
                      Detections ({item.detections.length}):
                    </span>
                    {item.detections.map((det, idx) => {
                      const isActive = det.id === activeDetection.id;
                      return (
                        <button
                          key={det.id}
                          type="button"
                          onClick={() => onSelectDetection(det.id)}
                          className={`inline-flex items-center gap-1.5 rounded border px-2 py-1 font-mono text-[11px] transition ${
                            isActive
                              ? "border-sky-500 bg-sky-500/15 text-sky-200"
                              : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
                          }`}
                        >
                          <ReviewStatusDot status={det.review_status} />
                          <span>
                            #{idx + 1} {formatStage1ClassLabel(det.stage1_class)}{" "}
                            {formatConfidence(det.stage1_conf)}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                )}

                {/* Active Detection Telemetry Strip */}
                <div className="space-y-2.5 rounded border border-zinc-800/80 bg-zinc-950/75 p-2.5 font-mono text-[11px]">
                  <div className="flex flex-wrap items-start gap-x-5 gap-y-2">
                    <div className="min-w-0">
                      <div className="text-[9px] uppercase text-zinc-500">
                        Stage 1 Class
                      </div>
                      <div className="mt-1">
                        <ClassBadge
                          stage1Class={activeDetection.stage1_class}
                          confidence={activeDetection.stage1_conf}
                          compact
                          noWrap
                        />
                      </div>
                    </div>

                    <div className="min-w-0">
                      <div className="text-[9px] uppercase text-zinc-500">
                        Stage 2 Sub-Type
                      </div>
                      <div className="mt-1">
                        {activeDetection.stage2_subtype ? (
                          <Stage2SubtypeBadge
                            subtype={activeDetection.stage2_subtype}
                            confidence={activeDetection.stage2_conf}
                            compact
                            noWrap
                          />
                        ) : (
                          <span className="inline-block whitespace-nowrap rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 text-[10px] text-zinc-500">
                            {stage2Active ? "Abstained" : "Stage 2 Inactive"}
                          </span>
                        )}
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-3 gap-3 border-t border-zinc-800/70 pt-2">
                    <div className="min-w-0">
                      <div className="text-[9px] uppercase text-zinc-500">
                        BBox (xyxy)
                      </div>
                      <div className="mt-0.5 whitespace-nowrap text-zinc-300 tabular-nums">
                        [{Math.round(activeDetection.bbox_x1)},{" "}
                        {Math.round(activeDetection.bbox_y1)},{" "}
                        {Math.round(activeDetection.bbox_x2)},{" "}
                        {Math.round(activeDetection.bbox_y2)}]
                      </div>
                    </div>

                    <div className="min-w-0">
                      <div className="text-[9px] uppercase text-zinc-500">
                        Inference
                      </div>
                      <div className="mt-0.5 whitespace-nowrap text-zinc-300 tabular-nums">
                        {activeDetection.inference_ms.toFixed(1)} ms
                      </div>
                    </div>

                    <div className="min-w-0">
                      <div className="text-[9px] uppercase text-zinc-500">
                        Detection ID
                      </div>
                      <div className="mt-0.5 whitespace-nowrap text-zinc-300 tabular-nums">
                        #{activeDetection.id}
                      </div>
                    </div>
                  </div>
                </div>

                {/* Analyst Notes Textarea */}
                <div>
                  <div className="mb-1 flex items-center justify-between">
                    <label
                      htmlFor="analyst-notes"
                      className="font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400"
                    >
                      Analyst Notes (Recorded in Chain-of-Custody Audit Log)
                    </label>
                    {notesChanged && (
                      <button
                        type="button"
                        disabled={submittingReview}
                        onClick={() =>
                          onSubmitReview(activeDetection.review_status)
                        }
                        className="inline-flex items-center gap-1 rounded border border-sky-500/40 bg-sky-500/10 px-2 py-0.5 font-mono text-[10px] text-sky-300 transition hover:bg-sky-500/20 disabled:opacity-50"
                      >
                        <Save className="h-3 w-3" />
                        Save Notes
                      </button>
                    )}
                  </div>
                  <textarea
                    id="analyst-notes"
                    rows={3}
                    value={notesDraft}
                    onChange={(e) => onNotesDraftChange(e.target.value)}
                    placeholder="Document corroborating observations, lighting/occlusion caveats, or chain-of-custody notes…"
                    className="w-full resize-y rounded border border-zinc-700/80 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-600 focus:border-sky-500 focus:outline-none"
                  />
                </div>

                {/* Verdict Action Buttons */}
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={submittingReview}
                    onClick={() => onSubmitReview("confirmed")}
                    className={`inline-flex flex-1 items-center justify-center gap-2 rounded border px-3 py-2 font-mono text-xs font-semibold transition disabled:opacity-50 ${
                      activeDetection.review_status === "confirmed"
                        ? "border-emerald-400 bg-emerald-600 text-white shadow-sm shadow-emerald-950/60"
                        : "border-emerald-500/45 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25"
                    }`}
                  >
                    {submittingReview ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <CheckCircle2 className="h-3.5 w-3.5" />
                    )}
                    <span>Confirm</span>
                    <kbd className="rounded border border-emerald-400/40 bg-black/30 px-1.5 py-0.5 text-[10px]">
                      C
                    </kbd>
                  </button>

                  <button
                    type="button"
                    disabled={submittingReview}
                    onClick={() => onSubmitReview("false_alarm")}
                    className={`inline-flex flex-1 items-center justify-center gap-2 rounded border px-3 py-2 font-mono text-xs font-semibold transition disabled:opacity-50 ${
                      activeDetection.review_status === "false_alarm"
                        ? "border-orange-400 bg-orange-600 text-white shadow-sm shadow-orange-950/60"
                        : "border-orange-500/45 bg-orange-500/15 text-orange-200 hover:bg-orange-500/25"
                    }`}
                  >
                    {submittingReview ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <XCircle className="h-3.5 w-3.5" />
                    )}
                    <span>False Alarm</span>
                    <kbd className="rounded border border-orange-400/40 bg-black/30 px-1.5 py-0.5 text-[10px]">
                      F
                    </kbd>
                  </button>

                  <button
                    type="button"
                    disabled={submittingReview}
                    onClick={() => onSubmitReview("pending")}
                    className={`inline-flex items-center justify-center gap-1.5 rounded border px-3 py-2 font-mono text-xs font-medium transition disabled:opacity-50 ${
                      activeDetection.review_status === "pending"
                        ? "border-zinc-500 bg-zinc-800 text-zinc-100"
                        : "border-zinc-700 bg-zinc-900 text-zinc-300 hover:border-zinc-500 hover:bg-zinc-800"
                    }`}
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    <span>Reset to Pending</span>
                  </button>
                </div>

                {/* Bulk Cluster Review Buttons when item belongs to a multi-item dHash cluster */}
                {item.cluster_id &&
                  (item.cluster_size ?? 1) > 1 &&
                  onSubmitClusterReview && (
                    <div className="rounded border border-cyan-500/35 bg-cyan-950/20 p-2.5">
                      <div className="mb-2 flex items-center justify-between font-mono text-[10px] text-cyan-200">
                        <span className="flex items-center gap-1.5 font-semibold uppercase tracking-wider">
                          <CopyIcon className="h-3 w-3 text-cyan-400" />
                          Visual Burst Cluster ({item.cluster_size} similar
                          items · {item.cluster_flagged_count ?? 1} flagged)
                        </span>
                        <span className="text-cyan-400/80">{item.cluster_id}</span>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          disabled={submittingReview}
                          onClick={() => onSubmitClusterReview("confirmed")}
                          className="inline-flex flex-1 items-center justify-center gap-1.5 rounded border border-emerald-500/50 bg-emerald-500/15 px-2.5 py-1.5 font-mono text-[11px] font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-50"
                        >
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          <span>Confirm Cluster</span>
                          <kbd className="rounded border border-emerald-400/40 bg-black/30 px-1 py-0.5 text-[9px]">
                            Shift+C
                          </kbd>
                        </button>
                        <button
                          type="button"
                          disabled={submittingReview}
                          onClick={() => onSubmitClusterReview("false_alarm")}
                          className="inline-flex flex-1 items-center justify-center gap-1.5 rounded border border-orange-500/50 bg-orange-500/15 px-2.5 py-1.5 font-mono text-[11px] font-semibold text-orange-200 transition hover:bg-orange-500/25 disabled:opacity-50"
                        >
                          <XCircle className="h-3.5 w-3.5" />
                          <span>False Alarm Cluster</span>
                          <kbd className="rounded border border-orange-400/40 bg-black/30 px-1 py-0.5 text-[9px]">
                            Shift+F
                          </kbd>
                        </button>
                      </div>
                    </div>
                  )}

                {/* Review Feedback / Timestamp */}
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                  <div className="flex items-center gap-1.5 font-mono text-zinc-500">
                    <Clock className="h-3 w-3" />
                    <span>
                      {activeDetection.reviewed_at
                        ? `Last reviewed: ${formatTimestamp(activeDetection.reviewed_at)}`
                        : "Not yet reviewed"}
                    </span>
                  </div>

                  {reviewFeedback && (
                    <span className="inline-flex items-center gap-1 font-mono text-emerald-400">
                      <Check className="h-3 w-3" />
                      {reviewFeedback}
                    </span>
                  )}
                  {reviewError && (
                    <span className="font-mono text-red-400">{reviewError}</span>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Chain-of-Custody Integrity + EXIF / GPS Metadata Table */}
        <div className="flex flex-col gap-4 xl:col-span-5">
          {/* Forensic File Identity & Cryptographic Hash */}
          <div className="rounded-md border border-zinc-800/90 bg-[#0e121a] p-4">
            <div className="flex items-center gap-1.5 border-b border-zinc-800 pb-2.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
              <Fingerprint className="h-3.5 w-3.5 text-sky-400" />
              <span>Chain-of-Custody &amp; File Integrity</span>
            </div>

            <div className="mt-3 space-y-3 text-xs">
              {/* Full SHA-256 */}
              <div>
                <div className="mb-1 flex items-center justify-between">
                  <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                    SHA-256 Digest{" "}
                    {item.media_type === "archive_image"
                      ? "(Source Container)"
                      : item.media_type === "video_frame"
                        ? "(Source Video)"
                        : "(Source File)"}
                  </span>
                  <CopyButton
                    value={item.sha256}
                    label="Copy SHA-256"
                    title="Copy full 64-character SHA-256 digest"
                  />
                </div>
                <code className="block rounded border border-zinc-800 bg-zinc-950 px-2.5 py-2 font-mono text-[11px] leading-relaxed break-all text-emerald-300/95">
                  {item.sha256}
                </code>
              </div>

              {/* Perceptual dHash & Cluster */}
              {item.dhash && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-zinc-800/80 bg-zinc-950/70 px-2.5 py-2">
                  <div>
                    <div className="font-mono text-[9px] uppercase text-zinc-500">
                      Perceptual dHash (64-bit)
                    </div>
                    <code className="font-mono text-[11px] text-cyan-300">
                      {item.dhash}
                    </code>
                  </div>
                  <CopyButton
                    value={item.dhash}
                    label="Copy dHash"
                    title="Copy 16-char perceptual dHash for cross-case similarity search"
                  />
                </div>
              )}

              {/* Source Path */}
              <div>
                <div className="mb-1 flex items-center justify-between">
                  <span className="flex items-center gap-1 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                    <FolderOpen className="h-3 w-3" />
                    Source Path
                  </span>
                  <CopyButton value={item.source_path} label="Copy" />
                </div>
                <code className="block rounded border border-zinc-800 bg-zinc-950 px-2.5 py-2 font-mono text-[11px] leading-relaxed break-all text-zinc-200">
                  {item.source_path}
                </code>
              </div>

              {/* Archive Member (ZIP / OOXML) */}
              {item.archive_member && (
                <div>
                  <div className="mb-1 flex items-center justify-between">
                    <span className="flex items-center gap-1 font-mono text-[10px] font-semibold uppercase tracking-wider text-violet-400">
                      <Archive className="h-3 w-3" />
                      {isOfficeArchiveItem(item)
                        ? "In-Memory Office / OOXML Media Member"
                        : "In-Memory ZIP Archive Member"}
                    </span>
                    <CopyButton value={item.archive_member} label="Copy" />
                  </div>
                  <code className="block rounded border border-violet-500/30 bg-violet-950/20 px-2.5 py-2 font-mono text-[11px] break-all text-violet-200">
                    {item.archive_member}
                  </code>
                </div>
              )}

              {/* Video Frame Timestamp */}
              {item.frame_timestamp_ms !== null && (
                <div className="flex items-center justify-between rounded border border-cyan-500/30 bg-cyan-950/20 px-3 py-2">
                  <span className="flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
                    <Film className="h-3.5 w-3.5" />
                    Video Frame Offset
                  </span>
                  <span className="font-mono text-xs font-bold text-cyan-200 tabular-nums">
                    {formatVideoTimestamp(item.frame_timestamp_ms)}{" "}
                    <span className="text-[10px] font-normal text-cyan-400/80">
                      ({item.frame_timestamp_ms.toLocaleString()} ms)
                    </span>
                  </span>
                </div>
              )}

              {/* File Technical Properties Grid */}
              <div className="grid grid-cols-2 gap-2 pt-1">
                <div className="rounded border border-zinc-800/80 bg-zinc-950/70 px-2.5 py-2">
                  <div className="font-mono text-[9px] uppercase text-zinc-500">
                    Detected MIME
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] text-zinc-200">
                    {item.detected_mime}
                  </div>
                </div>

                <div className="rounded border border-zinc-800/80 bg-zinc-950/70 px-2.5 py-2">
                  <div className="font-mono text-[9px] uppercase text-zinc-500">
                    File Extension
                  </div>
                  <div
                    className={`mt-0.5 font-mono text-[11px] ${
                      item.extension_mismatch
                        ? "font-bold text-red-400"
                        : "text-zinc-200"
                    }`}
                  >
                    {item.file_extension || "(none)"}
                  </div>
                </div>

                <div className="rounded border border-zinc-800/80 bg-zinc-950/70 px-2.5 py-2">
                  <div className="font-mono text-[9px] uppercase text-zinc-500">
                    File Size
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] text-zinc-200 tabular-nums">
                    {formatBytes(item.file_size_bytes)}{" "}
                    <span className="text-[10px] text-zinc-500">
                      ({item.file_size_bytes.toLocaleString()} B)
                    </span>
                  </div>
                </div>

                <div className="rounded border border-zinc-800/80 bg-zinc-950/70 px-2.5 py-2">
                  <div className="font-mono text-[9px] uppercase text-zinc-500">
                    Dimensions / Color
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] text-zinc-200 tabular-nums">
                    {item.image_width && item.image_height
                      ? `${item.image_width} × ${item.image_height} px`
                      : "—"}
                    {item.has_alpha && (
                      <span className="ml-1.5 rounded border border-sky-500/35 bg-sky-500/10 px-1 py-0.5 text-[9px] text-sky-300">
                        ALPHA
                      </span>
                    )}
                  </div>
                </div>

                <div className="rounded border border-zinc-800/80 bg-zinc-950/70 px-2.5 py-2">
                  <div className="font-mono text-[9px] uppercase text-zinc-500">
                    Scanned At
                  </div>
                  <div className="mt-0.5 font-mono text-[10px] text-zinc-300 tabular-nums">
                    {formatTimestamp(item.scanned_at)}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Parsed EXIF & GPS Metadata Table */}
          <div className="rounded-md border border-zinc-800/90 bg-[#0e121a] p-4">
            <div className="flex items-center justify-between border-b border-zinc-800 pb-2.5">
              <div className="flex items-center gap-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
                <Camera className="h-3.5 w-3.5 text-sky-400" />
                <span>EXIF / GPS Forensic Metadata</span>
              </div>
              {parsedExif?.gps && (
                <span className="inline-flex items-center gap-1 rounded border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
                  <MapPin className="h-3 w-3" />
                  GPS PRESENT
                </span>
              )}
            </div>

            {exifRows.length === 0 ? (
              <div className="mt-3 flex items-center gap-2 rounded border border-zinc-800/70 bg-zinc-950/50 px-3 py-3 text-xs text-zinc-500">
                <FileCode2 className="h-4 w-4 shrink-0 text-zinc-600" />
                <span>No EXIF camera, capture timestamp, or GPS tags embedded.</span>
              </div>
            ) : (
              <div className="mt-3 overflow-hidden rounded border border-zinc-800">
                <table className="w-full border-collapse text-left text-xs">
                  <tbody className="divide-y divide-zinc-800/80">
                    {exifRows.map((row) => (
                      <tr key={row.key} className="bg-zinc-950/70">
                        <th className="w-36 border-r border-zinc-800/80 bg-[#0c1018] px-2.5 py-2 font-mono text-[10px] font-semibold uppercase tracking-wide text-zinc-400">
                          {row.label}
                        </th>
                        <td className="px-2.5 py-2 font-mono text-[11px] break-all text-zinc-200">
                          <div className="flex items-center justify-between gap-2">
                            <span
                              className={
                                row.isGps
                                  ? "font-semibold text-emerald-300"
                                  : undefined
                              }
                            >
                              {row.value}
                            </span>
                            {row.copyValue && (
                              <CopyButton
                                value={row.copyValue}
                                title={`Copy ${row.label}`}
                              />
                            )}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Full-Resolution Lightbox Modal */}
      {lightboxOpen && !imageError && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/90 p-6 backdrop-blur-xs"
          onClick={() => setLightbox(false)}
        >
          <button
            type="button"
            onClick={() => setLightbox(false)}
            className="absolute top-4 right-4 rounded border border-zinc-700 bg-zinc-900 p-2 text-zinc-200 hover:bg-zinc-800"
            aria-label="Close full-resolution preview"
          >
            <X className="h-5 w-5" />
          </button>
          <img
            src={fullPreviewUrl}
            alt={`Full resolution evidence #${item.id}`}
            onClick={(e) => e.stopPropagation()}
            className="max-h-[90vh] max-w-[92vw] rounded border border-zinc-700 bg-black object-contain shadow-2xl"
          />
        </div>
      )}
    </section>
  );
}
