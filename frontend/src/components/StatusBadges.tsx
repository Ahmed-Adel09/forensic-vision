"use client";

import {
  AlertTriangle,
  Archive,
  CheckCircle2,
  Clock,
  Copy,
  FileText,
  Film,
  HardDrive,
  Image as ImageIcon,
  Layers,
  PauseCircle,
  Radio,
  ShieldAlert,
  XCircle,
} from "lucide-react";
import type { CaseStatus, EvidenceItem, ReviewStatus } from "@/lib/api";
import {
  formatConfidence,
  formatMediaTypeTag,
  isLowResOrGraphic,
  isOfficeArchiveItem,
} from "@/lib/format";

export function CaseStatusBadge({ status }: { status: CaseStatus | string }) {
  switch (status) {
    case "running":
      return (
        <span className="inline-flex items-center gap-1.5 rounded border border-sky-500/40 bg-sky-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-sky-300">
          <span className="relative flex h-2 w-2">
            <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-sky-400 opacity-75" />
            <span className="relative inline-flex h-2 w-2 rounded-full bg-sky-400" />
          </span>
          running
        </span>
      );
    case "paused":
      return (
        <span className="inline-flex items-center gap-1 rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-amber-300">
          <PauseCircle className="h-3 w-3" />
          paused
        </span>
      );
    case "completed":
      return (
        <span className="inline-flex items-center gap-1 rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-emerald-300">
          <CheckCircle2 className="h-3 w-3" />
          completed
        </span>
      );
    case "failed":
      return (
        <span className="inline-flex items-center gap-1 rounded border border-red-500/50 bg-red-500/20 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-red-300">
          <XCircle className="h-3 w-3" />
          failed
        </span>
      );
    case "created":
    default:
      return (
        <span className="inline-flex items-center gap-1 rounded border border-zinc-600/70 bg-zinc-800/90 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
          <Clock className="h-3 w-3" />
          {status || "created"}
        </span>
      );
  }
}

export function ReviewStatusBadge({ status }: { status: ReviewStatus | string }) {
  switch (status) {
    case "confirmed":
      return (
        <span className="inline-flex items-center gap-1 rounded border border-emerald-500/45 bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wide text-emerald-300">
          <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
          confirmed
        </span>
      );
    case "false_alarm":
      return (
        <span className="inline-flex items-center gap-1 rounded border border-orange-500/45 bg-orange-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wide text-orange-300">
          <span className="h-1.5 w-1.5 rounded-full bg-orange-400" />
          false alarm
        </span>
      );
    case "pending":
    default:
      return (
        <span className="inline-flex items-center gap-1 rounded border border-zinc-600/80 bg-zinc-800 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wide text-zinc-300">
          <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
          pending
        </span>
      );
  }
}

export function ReviewStatusDot({
  status,
  title,
}: {
  status: ReviewStatus | null;
  title?: string;
}) {
  if (status === "confirmed") {
    return (
      <span
        title={title || "Confirmed"}
        className="inline-block h-2.5 w-2.5 shrink-0 rounded-full bg-emerald-400 ring-2 ring-emerald-400/25"
      />
    );
  }
  if (status === "false_alarm") {
    return (
      <span
        title={title || "False Alarm"}
        className="inline-block h-2.5 w-2.5 shrink-0 rounded-full bg-orange-400 ring-2 ring-orange-400/25"
      />
    );
  }
  if (status === "pending") {
    return (
      <span
        title={title || "Pending Review"}
        className="inline-block h-2.5 w-2.5 shrink-0 rounded-full bg-amber-400 ring-2 ring-amber-400/20"
      />
    );
  }
  return (
    <span
      title={title || "Clean (no detections)"}
      className="inline-block h-2.5 w-2.5 shrink-0 rounded-full bg-zinc-600 ring-2 ring-zinc-700/40"
    />
  );
}

export function formatStage1ClassLabel(stage1Class: string): string {
  return stage1Class.replace(/_/g, " ");
}

export function getStage1ClassColors(stage1Class: string): {
  badge: string;
  filterActive: string;
} {
  const cls = stage1Class.trim().toLowerCase();
  if (cls === "pistol" || cls === "handgun") {
    return {
      badge: "border-red-500/55 bg-red-500/15 text-red-300",
      filterActive: "bg-red-500/20 text-red-300 border-red-500/50",
    };
  }
  if (cls === "long_gun") {
    return {
      badge: "border-purple-500/55 bg-purple-500/20 text-purple-200",
      filterActive: "bg-purple-500/25 text-purple-200 border-purple-400/55",
    };
  }
  if (cls === "knife" || cls === "bladed_weapon") {
    return {
      badge: "border-orange-500/55 bg-orange-500/15 text-orange-300",
      filterActive: "bg-orange-500/20 text-orange-300 border-orange-500/50",
    };
  }
  return {
    badge: "border-sky-500/50 bg-sky-500/15 text-sky-300",
    filterActive: "bg-sky-500/20 text-sky-300 border-sky-500/50",
  };
}

export function ClassBadge({
  stage1Class,
  confidence,
  compact = false,
  noWrap = false,
}: {
  stage1Class: string;
  confidence?: number;
  compact?: boolean;
  noWrap?: boolean;
}) {
  const styles = getStage1ClassColors(stage1Class).badge;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded border font-mono font-semibold uppercase tracking-wide tabular-nums ${styles} ${
        noWrap ? "whitespace-nowrap " : ""
      }${compact ? "px-1.5 py-0.5 text-[10px]" : "px-2 py-0.5 text-[11px]"}`}
    >
      <span>{formatStage1ClassLabel(stage1Class)}</span>
      {typeof confidence === "number" && (
        <span className="opacity-90">{formatConfidence(confidence)}</span>
      )}
    </span>
  );
}

const STAGE2_REJECT_SUBTYPES = new Set([
  "non_weapon_false_positive",
  "graphic_icon",
  "replica_toy",
]);

const STAGE2_LONG_GUN_SUBTYPES = new Set(["rifle", "shotgun"]);
const STAGE2_BLADED_SUBTYPES = new Set([
  "kitchen_knife",
  "folding_tactical_knife",
]);

export function formatStage2SubtypeLabel(subtype: string): string {
  return subtype.replace(/_/g, " ");
}

export function Stage2SubtypeBadge({
  subtype,
  confidence,
  compact = false,
  noWrap = false,
}: {
  subtype: string | null | undefined;
  confidence?: number | null;
  compact?: boolean;
  noWrap?: boolean;
}) {
  if (!subtype) return null;

  const normalized = subtype.trim().toLowerCase();
  const isReject = STAGE2_REJECT_SUBTYPES.has(normalized);
  const styles = isReject
    ? "border-amber-500/45 bg-amber-500/10 text-amber-300"
    : STAGE2_LONG_GUN_SUBTYPES.has(normalized)
      ? "border-purple-500/50 bg-purple-500/20 text-purple-200"
      : STAGE2_BLADED_SUBTYPES.has(normalized)
        ? "border-orange-500/45 bg-orange-500/15 text-orange-200"
        : "border-fuchsia-500/45 bg-fuchsia-500/15 text-fuchsia-200";

  return (
    <span
      title={
        isReject
          ? `Stage 2 classified as likely non-weapon / false positive: ${subtype}`
          : `Stage 2 fine-grained weapon sub-type: ${subtype}`
      }
      className={`inline-flex items-center gap-1 rounded border font-mono font-semibold tracking-wide tabular-nums ${styles} ${
        noWrap ? "whitespace-nowrap " : ""
      }${compact ? "px-1.5 py-0.5 text-[9px]" : "px-2 py-0.5 text-[11px]"}`}
    >
      <span className="opacity-70">S2:</span>
      <span>{formatStage2SubtypeLabel(subtype)}</span>
      {typeof confidence === "number" && (
        <span className="opacity-90">{formatConfidence(confidence)}</span>
      )}
    </span>
  );
}

export function MediaTypeBadge({
  item,
  compact = false,
}: {
  item: EvidenceItem;
  compact?: boolean;
}) {
  const label = formatMediaTypeTag(item);

  if (item.media_type === "video_frame") {
    return (
      <span
        className={`inline-flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-500/10 font-mono font-medium uppercase tracking-wide text-cyan-300 tabular-nums ${
          compact ? "px-1.5 py-0.5 text-[10px]" : "px-2 py-0.5 text-[11px]"
        }`}
      >
        <Film className={compact ? "h-2.5 w-2.5" : "h-3 w-3"} />
        {label}
      </span>
    );
  }

  if (item.media_type === "archive_image") {
    const isOffice = isOfficeArchiveItem(item);
    return (
      <span
        title={
          isOffice
            ? `Embedded image inside Office/ZIP container (${label})`
            : "Embedded image inside ZIP archive"
        }
        className={`inline-flex items-center gap-1 rounded border font-mono font-medium uppercase tracking-wide ${
          isOffice
            ? "border-indigo-500/45 bg-indigo-500/15 text-indigo-300"
            : "border-violet-500/40 bg-violet-500/15 text-violet-300"
        } ${compact ? "px-1.5 py-0.5 text-[10px]" : "px-2 py-0.5 text-[11px]"}`}
      >
        {isOffice ? (
          <FileText className={compact ? "h-2.5 w-2.5" : "h-3 w-3"} />
        ) : (
          <Archive className={compact ? "h-2.5 w-2.5" : "h-3 w-3"} />
        )}
        {label}
      </span>
    );
  }

  if (item.media_type === "disk_image_file") {
    return (
      <span
        title="Read-only file extracted from raw forensic disk image"
        className={`inline-flex items-center gap-1 rounded border border-teal-500/45 bg-teal-500/15 font-mono font-medium uppercase tracking-wide text-teal-300 ${
          compact ? "px-1.5 py-0.5 text-[10px]" : "px-2 py-0.5 text-[11px]"
        }`}
      >
        <HardDrive className={compact ? "h-2.5 w-2.5" : "h-3 w-3"} />
        {label}
      </span>
    );
  }

  return (
    <span
      className={`inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-800/90 font-mono font-medium uppercase tracking-wide text-zinc-300 ${
        compact ? "px-1.5 py-0.5 text-[10px]" : "px-2 py-0.5 text-[11px]"
      }`}
    >
      <ImageIcon className={compact ? "h-2.5 w-2.5" : "h-3 w-3"} />
      {label}
    </span>
  );
}

export function ExtensionMismatchBadge({
  fileExtension,
  detectedMime,
  compact = false,
}: {
  fileExtension?: string;
  detectedMime?: string;
  compact?: boolean;
}) {
  const tooltip =
    fileExtension !== undefined && detectedMime
      ? `Disguised file: extension "${fileExtension || "(none)"}" contradicts magic-byte MIME "${detectedMime}"`
      : "Disguised file: extension contradicts magic-byte header";

  return (
    <span
      title={tooltip}
      className={`inline-flex items-center gap-1 rounded border border-red-400/80 bg-red-600 font-mono font-bold uppercase tracking-wider text-white shadow-sm shadow-red-950/70 ${
        compact ? "px-1.5 py-0.5 text-[9px]" : "px-2 py-0.5 text-[10px]"
      }`}
    >
      <AlertTriangle className={compact ? "h-2.5 w-2.5" : "h-3 w-3"} />
      EXTENSION MISMATCH
    </span>
  );
}

export function LowResGraphicBadge({
  item,
  compact = false,
}: {
  item: EvidenceItem;
  compact?: boolean;
}) {
  const info = isLowResOrGraphic(item);
  if (!info.flagged) return null;

  return (
    <span
      title={info.reason}
      className={`inline-flex items-center gap-1 rounded border border-slate-500/50 bg-slate-800/90 font-mono font-semibold uppercase tracking-wide text-slate-300 ${
        compact ? "px-1.5 py-0.5 text-[9px]" : "px-2 py-0.5 text-[10px]"
      }`}
    >
      <Layers className={compact ? "h-2.5 w-2.5 text-sky-400" : "h-3 w-3 text-sky-400"} />
      LOW-RES / GRAPHIC
    </span>
  );
}

export function ClusterCountBadge({
  clusterSize,
  compact = false,
}: {
  clusterSize?: number;
  compact?: boolean;
}) {
  if (!clusterSize || clusterSize <= 1) return null;

  return (
    <span
      title={`Visual burst cluster: ${clusterSize} perceptually similar items (dHash)`}
      className={`inline-flex items-center gap-1 rounded border border-cyan-500/45 bg-cyan-500/15 font-mono font-bold uppercase tracking-wide text-cyan-200 tabular-nums ${
        compact ? "px-1.5 py-0.5 text-[9px]" : "px-2 py-0.5 text-[10px]"
      }`}
    >
      <Copy className={compact ? "h-2.5 w-2.5" : "h-3 w-3"} />
      ×{clusterSize} SIMILAR
    </span>
  );
}

export function AuditEventBadge({ eventType }: { eventType: string }) {
  const styles: Record<string, string> = {
    case_created: "border-sky-500/40 bg-sky-500/15 text-sky-300",
    case_updated: "border-sky-500/40 bg-sky-500/15 text-sky-300",
    scan_started: "border-cyan-500/40 bg-cyan-500/15 text-cyan-300",
    scan_resumed: "border-cyan-500/40 bg-cyan-500/15 text-cyan-300",
    scan_paused: "border-amber-500/40 bg-amber-500/15 text-amber-300",
    scan_completed: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
    scan_failed: "border-red-500/50 bg-red-500/20 text-red-300",
    detection_reviewed: "border-violet-500/40 bg-violet-500/15 text-violet-300",
    cluster_review: "border-fuchsia-500/45 bg-fuchsia-500/15 text-fuchsia-200",
    archive_safety_skip: "border-red-500/45 bg-red-500/15 text-red-300",
    disk_image_adapter_unavailable: "border-amber-500/45 bg-amber-500/15 text-amber-300",
    report_exported: "border-teal-500/40 bg-teal-500/15 text-teal-300",
    provider_fallback: "border-amber-500/40 bg-amber-500/15 text-amber-300",
    item_decode_error: "border-orange-500/40 bg-orange-500/15 text-orange-300",
  };

  return (
    <span
      className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wide ${
        styles[eventType] || "border-zinc-700 bg-zinc-800 text-zinc-300"
      }`}
    >
      {eventType === "scan_failed" ? (
        <ShieldAlert className="h-3 w-3" />
      ) : (
        <Radio className="h-3 w-3 opacity-70" />
      )}
      {eventType}
    </span>
  );
}
