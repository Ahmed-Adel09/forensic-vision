"use client";

import { useEffect, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  ImageOff,
  LayoutGrid,
  List,
  Loader2,
  ShieldCheck,
} from "lucide-react";
import { getEvidencePreviewUrl, type EvidenceItem } from "@/lib/api";
import {
  getAggregateReviewStatus,
  getEvidenceDisplayName,
} from "@/lib/format";
import {
  ClassBadge,
  ClusterCountBadge,
  ExtensionMismatchBadge,
  LowResGraphicBadge,
  MediaTypeBadge,
  ReviewStatusDot,
  Stage2SubtypeBadge,
} from "./StatusBadges";

interface EvidenceQueuePaneProps {
  items: EvidenceItem[];
  total: number;
  page: number;
  pageSize: number;
  loading: boolean;
  selectedItemId: number | null;
  previewVersions: Record<number, number>;
  onSelectItem: (item: EvidenceItem) => void;
  onPageChange: (page: number) => void;
  onPageSizeChange: (pageSize: number) => void;
}

function EvidenceThumbnail({
  itemId,
  cacheBust,
  alt,
  className,
}: {
  itemId: number;
  cacheBust?: number;
  alt: string;
  className: string;
}) {
  const [errored, setErrored] = useState(false);

  useEffect(() => {
    setErrored(false);
  }, [itemId, cacheBust]);

  if (errored) {
    return (
      <div
        className={`flex items-center justify-center bg-zinc-950 text-zinc-600 ${className}`}
      >
        <ImageOff className="h-5 w-5" />
      </div>
    );
  }

  return (
    <img
      src={getEvidencePreviewUrl(itemId, { maxWidth: 320, cacheBust })}
      alt={alt}
      loading="lazy"
      onError={() => setErrored(true)}
      className={`bg-black object-cover ${className}`}
    />
  );
}

export function EvidenceQueuePane({
  items,
  total,
  page,
  pageSize,
  loading,
  selectedItemId,
  previewVersions,
  onSelectItem,
  onPageChange,
  onPageSizeChange,
}: EvidenceQueuePaneProps) {
  const [viewMode, setViewMode] = useState<"list" | "grid">("list");
  const itemRefs = useRef<Map<number, HTMLButtonElement>>(new Map());

  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  // Keep selected item visible when navigating via keyboard shortcuts
  useEffect(() => {
    if (selectedItemId === null) return;
    const node = itemRefs.current.get(selectedItemId);
    if (node) {
      node.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [selectedItemId]);

  return (
    <aside className="flex h-full min-h-0 flex-col border-r border-zinc-800/90 bg-[#0c0f16]">
      {/* Queue Header */}
      <div className="flex items-center justify-between gap-2 border-b border-zinc-800/90 px-3 py-2">
        <div className="flex items-center gap-2">
          <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
            Evidence Queue
          </span>
          <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400 tabular-nums">
            {total.toLocaleString()}
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <select
            aria-label="Items per page"
            value={pageSize}
            onChange={(e) => onPageSizeChange(Number(e.target.value))}
            className="rounded border border-zinc-800 bg-zinc-950 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300 focus:border-sky-500 focus:outline-none"
          >
            <option value={25}>25 / pg</option>
            <option value={50}>50 / pg</option>
            <option value={100}>100 / pg</option>
          </select>

          <div className="flex items-center rounded border border-zinc-800 bg-zinc-950 p-0.5">
            <button
              type="button"
              onClick={() => setViewMode("list")}
              title="Compact list view"
              className={`rounded p-1 transition ${
                viewMode === "list"
                  ? "bg-zinc-800 text-sky-300"
                  : "text-zinc-500 hover:text-zinc-300"
              }`}
            >
              <List className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setViewMode("grid")}
              title="Thumbnail grid view"
              className={`rounded p-1 transition ${
                viewMode === "grid"
                  ? "bg-zinc-800 text-sky-300"
                  : "text-zinc-500 hover:text-zinc-300"
              }`}
            >
              <LayoutGrid className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Scrollable Evidence Items */}
      <div className="min-h-0 flex-1 overflow-y-auto p-2.5">
        {loading && items.length === 0 ? (
          <div className="flex flex-col items-center justify-center gap-2 py-16 text-xs text-zinc-500">
            <Loader2 className="h-5 w-5 animate-spin text-sky-400" />
            <span className="font-mono">Loading evidence items…</span>
          </div>
        ) : items.length === 0 ? (
          <div className="flex flex-col items-center justify-center gap-2 rounded-md border border-dashed border-zinc-800 px-4 py-16 text-center">
            <ShieldCheck className="h-7 w-7 text-zinc-600" />
            <p className="text-xs font-medium text-zinc-300">
              No evidence items match current filters
            </p>
            <p className="text-[11px] text-zinc-500">
              Adjust filter criteria or wait for scan detections to stream in.
            </p>
          </div>
        ) : viewMode === "list" ? (
          <div className="space-y-1.5">
            {items.map((item) => {
              const selected = item.id === selectedItemId;
              const topDet = item.detections[0];
              const extraCount = Math.max(0, item.detections.length - 1);
              const aggStatus = getAggregateReviewStatus(item.detections);
              const displayName = getEvidenceDisplayName(item);

              return (
                <button
                  key={item.id}
                  ref={(el) => {
                    if (el) {
                      itemRefs.current.set(item.id, el);
                    } else {
                      itemRefs.current.delete(item.id);
                    }
                  }}
                  type="button"
                  onClick={() => onSelectItem(item)}
                  className={`flex w-full items-stretch gap-2.5 rounded-md border p-2 text-left transition ${
                    selected
                      ? "border-sky-500/80 bg-sky-950/35 ring-1 ring-sky-500/40"
                      : item.extension_mismatch
                        ? "border-red-500/35 bg-[#121016] hover:border-red-400/60 hover:bg-[#19121a]"
                        : "border-zinc-800/90 bg-[#10141d] hover:border-zinc-700 hover:bg-[#151a25]"
                  }`}
                >
                  {/* Thumbnail */}
                  <div className="relative h-16 w-20 shrink-0 overflow-hidden rounded border border-zinc-800 bg-black">
                    <EvidenceThumbnail
                      itemId={item.id}
                      cacheBust={previewVersions[item.id]}
                      alt={`Evidence #${item.id}`}
                      className="h-full w-full"
                    />
                    <span className="absolute bottom-0.5 left-0.5 rounded bg-black/80 px-1 font-mono text-[9px] text-zinc-300">
                      #{item.id}
                    </span>
                  </div>

                  {/* Metadata */}
                  <div className="flex min-w-0 flex-1 flex-col justify-between gap-1">
                    <div className="flex items-start justify-between gap-1.5">
                      <span
                        title={item.archive_member || item.source_path}
                        className="truncate font-mono text-[11px] font-medium text-zinc-100"
                      >
                        {displayName}
                      </span>
                      <ReviewStatusDot
                        status={aggStatus}
                        title={
                          aggStatus
                            ? `Review status: ${aggStatus}`
                            : "No detections"
                        }
                      />
                    </div>

                    <div className="flex flex-wrap items-center gap-1">
                      {topDet ? (
                        <>
                          <ClassBadge
                            stage1Class={topDet.stage1_class}
                            confidence={topDet.stage1_conf}
                            compact
                          />
                          <Stage2SubtypeBadge
                            subtype={topDet.stage2_subtype}
                            confidence={topDet.stage2_conf}
                            compact
                          />
                        </>
                      ) : (
                        <span className="rounded border border-zinc-700 bg-zinc-800/80 px-1.5 py-0.5 font-mono text-[10px] uppercase text-zinc-400">
                          clean
                        </span>
                      )}
                      {extraCount > 0 && (
                        <span className="rounded border border-zinc-700 bg-zinc-900 px-1 py-0.5 font-mono text-[9px] text-zinc-300">
                          +{extraCount}
                        </span>
                      )}
                      <MediaTypeBadge item={item} compact />
                    </div>

                    <div className="flex flex-wrap items-center gap-1 pt-0.5">
                      {item.extension_mismatch && (
                        <ExtensionMismatchBadge
                          fileExtension={item.file_extension}
                          detectedMime={item.detected_mime}
                          compact
                        />
                      )}
                      <ClusterCountBadge
                        clusterSize={item.cluster_size}
                        compact
                      />
                      <LowResGraphicBadge item={item} compact />
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-2">
            {items.map((item) => {
              const selected = item.id === selectedItemId;
              const topDet = item.detections[0];
              const extraCount = Math.max(0, item.detections.length - 1);
              const aggStatus = getAggregateReviewStatus(item.detections);
              const displayName = getEvidenceDisplayName(item);

              return (
                <button
                  key={item.id}
                  ref={(el) => {
                    if (el) {
                      itemRefs.current.set(item.id, el);
                    } else {
                      itemRefs.current.delete(item.id);
                    }
                  }}
                  type="button"
                  onClick={() => onSelectItem(item)}
                  className={`flex flex-col overflow-hidden rounded-md border text-left transition ${
                    selected
                      ? "border-sky-500/80 bg-sky-950/35 ring-1 ring-sky-500/40"
                      : item.extension_mismatch
                        ? "border-red-500/40 bg-[#121016] hover:border-red-400/70"
                        : "border-zinc-800/90 bg-[#10141d] hover:border-zinc-700"
                  }`}
                >
                  <div className="relative aspect-[4/3] w-full overflow-hidden border-b border-zinc-800 bg-black">
                    <EvidenceThumbnail
                      itemId={item.id}
                      cacheBust={previewVersions[item.id]}
                      alt={`Evidence #${item.id}`}
                      className="h-full w-full"
                    />
                    <div className="absolute top-1.5 right-1.5 rounded-full bg-black/75 p-1">
                      <ReviewStatusDot status={aggStatus} />
                    </div>
                    <span className="absolute bottom-1 left-1 rounded bg-black/80 px-1 py-0.5 font-mono text-[9px] text-zinc-300">
                      #{item.id}
                    </span>
                    {item.extension_mismatch && (
                      <div className="absolute top-1 left-1">
                        <ExtensionMismatchBadge
                          fileExtension={item.file_extension}
                          detectedMime={item.detected_mime}
                          compact
                        />
                      </div>
                    )}
                  </div>

                  <div className="flex flex-1 flex-col gap-1 p-2">
                    <span
                      title={item.archive_member || item.source_path}
                      className="truncate font-mono text-[10px] font-medium text-zinc-200"
                    >
                      {displayName}
                    </span>
                    <div className="flex flex-wrap items-center gap-1">
                      {topDet ? (
                        <>
                          <ClassBadge
                            stage1Class={topDet.stage1_class}
                            confidence={topDet.stage1_conf}
                            compact
                          />
                          <Stage2SubtypeBadge
                            subtype={topDet.stage2_subtype}
                            confidence={topDet.stage2_conf}
                            compact
                          />
                        </>
                      ) : (
                        <span className="rounded border border-zinc-700 bg-zinc-800/80 px-1 py-0.5 font-mono text-[9px] uppercase text-zinc-400">
                          clean
                        </span>
                      )}
                      {extraCount > 0 && (
                        <span className="font-mono text-[9px] text-zinc-400">
                          +{extraCount}
                        </span>
                      )}
                    </div>
                    <div className="flex flex-wrap items-center gap-1">
                      <MediaTypeBadge item={item} compact />
                      <ClusterCountBadge
                        clusterSize={item.cluster_size}
                        compact
                      />
                      <LowResGraphicBadge item={item} compact />
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Pagination Footer */}
      <div className="flex items-center justify-between border-t border-zinc-800/90 bg-[#0a0d13] px-3 py-2 font-mono text-[11px] text-zinc-400">
        <button
          type="button"
          disabled={page <= 1 || loading}
          onClick={() => onPageChange(page - 1)}
          className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-zinc-300 transition hover:border-zinc-600 hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <ChevronLeft className="h-3.5 w-3.5" />
          Prev
        </button>

        <span className="tabular-nums">
          Page <strong className="text-zinc-100">{page}</strong> / {totalPages}
        </span>

        <button
          type="button"
          disabled={page >= totalPages || loading}
          onClick={() => onPageChange(page + 1)}
          className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-zinc-300 transition hover:border-zinc-600 hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-40"
        >
          Next
          <ChevronRight className="h-3.5 w-3.5" />
        </button>
      </div>
    </aside>
  );
}
