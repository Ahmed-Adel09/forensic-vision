"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  Fingerprint,
  Loader2,
  ScrollText,
  Shield,
  SlidersHorizontal,
} from "lucide-react";
import {
  ApiError,
  getCase,
  getHealth,
  listCaseAuditLogs,
  listCaseEvidence,
  pauseScan,
  resumeScan,
  reviewCluster,
  reviewDetection,
  startScan,
  type AuditLogEntry,
  type Case,
  type CaseStatus,
  type EvidenceItem,
  type PaginatedEvidenceResponse,
  type ReviewStatus,
} from "@/lib/api";
import { formatShortSha, parseJsonSafe } from "@/lib/format";
import { useScanTelemetry } from "@/hooks/useScanTelemetry";
import { AuditLogPanel } from "./AuditLogPanel";
import { CopyButton } from "./CopyButton";
import {
  DEFAULT_EVIDENCE_FILTERS,
  EvidenceFilterBar,
  type EvidenceFilters,
} from "./EvidenceFilterBar";
import { EvidenceInspectorPane } from "./EvidenceInspectorPane";
import { EvidenceQueuePane } from "./EvidenceQueuePane";
import { ExportReportMenu } from "./ExportReportMenu";
import { ScanTelemetryBar } from "./ScanTelemetryBar";

interface CaseWorkspaceProps {
  caseId: number;
}

export function CaseWorkspace({ caseId }: CaseWorkspaceProps) {
  const [caseData, setCaseData] = useState<Case | null>(null);
  const [caseLoading, setCaseLoading] = useState(true);
  const [caseError, setCaseError] = useState<string | null>(null);

  const [activeTab, setActiveTab] = useState<"triage" | "audit">("triage");

  // Filter & pagination state
  const [filters, setFilters] = useState<EvidenceFilters>(
    DEFAULT_EVIDENCE_FILTERS
  );
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(50);

  // Active Stage 1 & Stage 2 ONNX model classes reported by /api/health
  const [modelStage1Classes, setModelStage1Classes] = useState<string[]>([]);
  const [modelStage2Subtypes, setModelStage2Subtypes] = useState<string[]>([]);

  // Evidence state
  const [evidenceData, setEvidenceData] = useState<PaginatedEvidenceResponse>({
    total: 0,
    page: 1,
    page_size: 50,
    items: [],
    available_stage1_classes: [],
  });
  const [evidenceLoading, setEvidenceLoading] = useState(true);
  const [evidenceError, setEvidenceError] = useState<string | null>(null);

  // Selection & inspector review state
  const [selectedItemId, setSelectedItemId] = useState<number | null>(null);
  const [selectedDetectionId, setSelectedDetectionId] = useState<number | null>(
    null
  );
  const [notesDraft, setNotesDraft] = useState("");
  const [submittingReview, setSubmittingReview] = useState(false);
  const [reviewFeedback, setReviewFeedback] = useState<string | null>(null);
  const [reviewError, setReviewError] = useState<string | null>(null);
  const [previewVersions, setPreviewVersions] = useState<
    Record<number, number>
  >({});
  const [lightboxOpen, setLightboxOpen] = useState(false);

  // Scan controls state
  const [scanActionPending, setScanActionPending] = useState<
    "start" | "pause" | "resume" | null
  >(null);
  const [scanActionError, setScanActionError] = useState<string | null>(null);

  // Audit logs state
  const [auditLogs, setAuditLogs] = useState<AuditLogEntry[]>([]);
  const [auditLoading, setAuditLoading] = useState(false);

  // Global toast for report downloads / errors
  const [toast, setToast] = useState<{
    kind: "ok" | "error";
    text: string;
  } | null>(null);

  // Track pending page selection direction when keyboard navigating across pages
  const pendingSelectEdgeRef = useRef<"first" | "last" | null>(null);
  const evidenceAbortRef = useRef<AbortController | null>(null);
  const lastLiveRefreshAtRef = useRef<number>(0);
  const prevTelemetryRef = useRef<{
    status: string | null;
    scanned: number;
    flagged: number;
  }>({ status: null, scanned: 0, flagged: 0 });

  const showToast = useCallback((kind: "ok" | "error", text: string) => {
    setToast({ kind, text });
    window.setTimeout(() => {
      setToast((prev) => (prev?.text === text ? null : prev));
    }, 3500);
  }, []);

  // Real-time WebSocket progress + polling fallback
  const { progress, connectionState } = useScanTelemetry(caseId, caseData);

  const effectiveStatus: CaseStatus = useMemo(() => {
    if (progress && progress.status !== "not_found") {
      return progress.status;
    }
    return caseData?.status ?? "created";
  }, [progress, caseData]);

  // Surface the actually active execution provider and detect any provider fallback
  const { activeProvider, fallbackFromProvider } = useMemo(() => {
    const liveActive =
      progress?.active_provider || caseData?.provider || "CPUExecutionProvider";

    if (
      progress?.provider_fallback &&
      progress.requested_provider &&
      progress.requested_provider !== liveActive
    ) {
      return {
        activeProvider: liveActive,
        fallbackFromProvider: progress.requested_provider,
      };
    }

    for (let i = auditLogs.length - 1; i >= 0; i -= 1) {
      const entry = auditLogs[i];
      if (entry.event_type === "provider_fallback") {
        const parsed = parseJsonSafe(entry.details_json);
        const req = parsed?.requested_provider;
        const act = parsed?.active_provider;
        if (typeof req === "string" && req !== liveActive) {
          return {
            activeProvider: typeof act === "string" ? act : liveActive,
            fallbackFromProvider: req,
          };
        }
      }
    }

    return {
      activeProvider: liveActive,
      fallbackFromProvider: null as string | null,
    };
  }, [progress, caseData, auditLogs]);

  const stage2Active = Boolean(
    progress?.stage2_active ?? caseData?.stage2_active ?? false
  );
  const stage2ModelSha256 =
    progress?.stage2_model_sha256 ?? caseData?.stage2_model_sha256 ?? null;

  const availableStage1Classes = useMemo(() => {
    const merged: string[] = [];
    const seen = new Set<string>();
    const addClass = (cls: string | null | undefined) => {
      if (!cls) return;
      const trimmed = cls.trim();
      if (!trimmed) return;
      const key = trimmed.toLowerCase();
      if (!seen.has(key)) {
        seen.add(key);
        merged.push(trimmed);
      }
    };

    for (const cls of modelStage1Classes) {
      addClass(cls);
    }
    for (const cls of evidenceData.available_stage1_classes ?? []) {
      addClass(cls);
    }
    for (const item of evidenceData.items) {
      for (const det of item.detections) {
        addClass(det.stage1_class);
      }
    }
    return merged;
  }, [
    modelStage1Classes,
    evidenceData.available_stage1_classes,
    evidenceData.items,
  ]);

  const observedSubtypes = useMemo(() => {
    const merged: string[] = [];
    const seen = new Set<string>();
    const addSubtype = (sub: string | null | undefined) => {
      if (!sub) return;
      const trimmed = sub.trim();
      if (!trimmed) return;
      const key = trimmed.toLowerCase();
      if (!seen.has(key)) {
        seen.add(key);
        merged.push(trimmed);
      }
    };

    for (const sub of modelStage2Subtypes) {
      addSubtype(sub);
    }
    for (const item of evidenceData.items) {
      for (const det of item.detections) {
        addSubtype(det.stage2_subtype);
      }
    }
    return merged;
  }, [modelStage2Subtypes, evidenceData.items]);

  // Load case metadata
  const fetchCaseMetadata = useCallback(async () => {
    try {
      const data = await getCase(caseId);
      setCaseData(data);
      setCaseError(null);
    } catch (err) {
      if (err instanceof ApiError) {
        setCaseError(err.detail);
      } else if (err instanceof Error) {
        setCaseError(err.message);
      } else {
        setCaseError("Failed to load forensic case.");
      }
    } finally {
      setCaseLoading(false);
    }
  }, [caseId]);

  // Load audit logs
  const fetchAuditLogs = useCallback(async () => {
    setAuditLoading(true);
    try {
      const logs = await listCaseAuditLogs(caseId);
      setAuditLogs(logs);
    } catch {
      // Keep prior audit log list if transient failure
    } finally {
      setAuditLoading(false);
    }
  }, [caseId]);

  // Keep local caseData.provider synced if a fallback occurs mid-scan
  useEffect(() => {
    if (
      progress?.active_provider &&
      caseData &&
      progress.active_provider !== caseData.provider
    ) {
      setCaseData((prev) =>
        prev ? { ...prev, provider: progress.active_provider! } : prev
      );
      void fetchAuditLogs();
    }
  }, [progress?.active_provider, caseData, fetchAuditLogs]);

  // Load paginated evidence items
  const fetchEvidence = useCallback(
    async (silent = false) => {
      if (evidenceAbortRef.current) {
        evidenceAbortRef.current.abort();
      }
      const controller = new AbortController();
      evidenceAbortRef.current = controller;

      if (!silent) {
        setEvidenceLoading(true);
      }
      try {
        const res = await listCaseEvidence(
          caseId,
          {
            stage1_class:
              filters.stage1Class === "all" ? undefined : filters.stage1Class,
            stage2_subtype:
              filters.stage2Subtype === "all"
                ? undefined
                : filters.stage2Subtype,
            review_status:
              filters.reviewStatus === "all" ? undefined : filters.reviewStatus,
            min_conf: filters.minConf > 0 ? filters.minConf : undefined,
            extension_mismatch: filters.extensionMismatchOnly
              ? true
              : undefined,
            min_dimension: filters.ignoreTinyIcons ? 128 : undefined,
            flagged_only: filters.flaggedOnly,
            collapse_duplicates: filters.collapseDuplicates,
            page,
            page_size: pageSize,
          },
          controller.signal
        );
        if (controller.signal.aborted) return;

        setEvidenceData(res);
        setEvidenceError(null);

        // Preserve current selection if still present, or pick edge item on page flip
        setSelectedItemId((prevSelected) => {
          const edge = pendingSelectEdgeRef.current;
          pendingSelectEdgeRef.current = null;

          if (res.items.length === 0) {
            return null;
          }
          if (edge === "last") {
            return res.items[res.items.length - 1].id;
          }
          if (edge === "first") {
            return res.items[0].id;
          }
          if (
            prevSelected !== null &&
            res.items.some((it) => it.id === prevSelected)
          ) {
            return prevSelected;
          }
          return res.items[0].id;
        });
      } catch (err) {
        if (controller.signal.aborted) return;
        if (err instanceof ApiError) {
          setEvidenceError(err.detail);
        } else if (err instanceof Error) {
          setEvidenceError(err.message);
        } else {
          setEvidenceError("Failed to query case evidence.");
        }
      } finally {
        if (!controller.signal.aborted) {
          setEvidenceLoading(false);
        }
      }
    },
    [caseId, filters, page, pageSize]
  );

  // Initial load
  useEffect(() => {
    void fetchCaseMetadata();
    void fetchAuditLogs();
    void getHealth()
      .then((health) => {
        if (Array.isArray(health.stage1_classes) && health.stage1_classes.length > 0) {
          setModelStage1Classes(health.stage1_classes);
        }
        if (Array.isArray(health.stage2_classes) && health.stage2_classes.length > 0) {
          setModelStage2Subtypes(health.stage2_classes);
        }
      })
      .catch(() => {
        // Keep case-observed classes or fallback defaults if /api/health is unreachable
      });
  }, [fetchCaseMetadata, fetchAuditLogs]);

  // Refetch evidence whenever filters/pagination change
  useEffect(() => {
    void fetchEvidence(false);
    return () => {
      evidenceAbortRef.current?.abort();
    };
  }, [fetchEvidence]);

  // Live refresh evidence & audit logs as scan telemetry progresses or finishes
  useEffect(() => {
    if (!progress || progress.status === "not_found") return;
    const prev = prevTelemetryRef.current;

    const statusChanged =
      (prev.status !== null && prev.status !== progress.status) ||
      (caseData !== null &&
        caseData.status === "running" &&
        progress.status !== "running");
    const countsAdvanced =
      progress.total_flagged > prev.flagged ||
      (!filters.flaggedOnly && progress.total_files_scanned > prev.scanned);

    prevTelemetryRef.current = {
      status: progress.status,
      scanned: progress.total_files_scanned,
      flagged: progress.total_flagged,
    };

    if (statusChanged) {
      void fetchCaseMetadata();
      void fetchAuditLogs();
      void fetchEvidence(true);
      return;
    }

    if (countsAdvanced) {
      const now = Date.now();
      if (now - lastLiveRefreshAtRef.current >= 1200) {
        lastLiveRefreshAtRef.current = now;
        void fetchEvidence(true);
      }
    }
  }, [
    progress,
    caseData,
    filters.flaggedOnly,
    fetchCaseMetadata,
    fetchAuditLogs,
    fetchEvidence,
  ]);

  // Selected item & detection derivation
  const selectedItem: EvidenceItem | null = useMemo(() => {
    if (selectedItemId === null) return null;
    return evidenceData.items.find((it) => it.id === selectedItemId) ?? null;
  }, [evidenceData.items, selectedItemId]);

  const selectedIndex = useMemo(() => {
    if (selectedItemId === null) return -1;
    return evidenceData.items.findIndex((it) => it.id === selectedItemId);
  }, [evidenceData.items, selectedItemId]);

  // Sync active detection when selected item changes
  useEffect(() => {
    if (!selectedItem || selectedItem.detections.length === 0) {
      setSelectedDetectionId(null);
      setNotesDraft("");
      setReviewError(null);
      setReviewFeedback(null);
      return;
    }
    setSelectedDetectionId((prevDetId) => {
      const existing = selectedItem.detections.find((d) => d.id === prevDetId);
      return existing ? existing.id : selectedItem.detections[0].id;
    });
  }, [selectedItem]);

  const activeDetection = useMemo(() => {
    if (!selectedItem || selectedItem.detections.length === 0) return null;
    return (
      selectedItem.detections.find((d) => d.id === selectedDetectionId) ||
      selectedItem.detections[0]
    );
  }, [selectedItem, selectedDetectionId]);

  // Sync notes textarea whenever we switch to another detection
  const syncedDetectionIdRef = useRef<number | null>(null);
  useEffect(() => {
    const nextId = activeDetection?.id ?? null;
    if (syncedDetectionIdRef.current !== nextId) {
      syncedDetectionIdRef.current = nextId;
      setNotesDraft(activeDetection?.analyst_notes ?? "");
      setReviewError(null);
      setReviewFeedback(null);
    }
  }, [activeDetection]);

  // Scan controls
  const handleScanControl = useCallback(
    async (action: "start" | "pause" | "resume") => {
      setScanActionPending(action);
      setScanActionError(null);
      try {
        const updated =
          action === "start"
            ? await startScan(caseId)
            : action === "pause"
              ? await pauseScan(caseId)
              : await resumeScan(caseId);
        setCaseData(updated);
        void fetchAuditLogs();
        if (action === "pause") {
          void fetchEvidence(true);
        }
      } catch (err) {
        const msg =
          err instanceof ApiError
            ? err.detail
            : err instanceof Error
              ? err.message
              : `Scan ${action} failed.`;
        setScanActionError(msg);
      } finally {
        setScanActionPending(null);
      }
    },
    [caseId, fetchAuditLogs, fetchEvidence]
  );

  // Submit review verdict
  const handleSubmitReview = useCallback(
    async (nextStatus: ReviewStatus) => {
      if (!selectedItem || !activeDetection || submittingReview) return;

      setSubmittingReview(true);
      setReviewError(null);
      setReviewFeedback(null);

      try {
        const updatedDet = await reviewDetection(activeDetection.id, {
          review_status: nextStatus,
          analyst_notes: notesDraft.trim() ? notesDraft.trim() : null,
        });

        setEvidenceData((prev) => ({
          ...prev,
          items: prev.items.map((it) =>
            it.id !== selectedItem.id
              ? it
              : {
                  ...it,
                  detections: it.detections.map((d) =>
                    d.id === updatedDet.id ? updatedDet : d
                  ),
                }
          ),
        }));

        // Bust cached preview image so backend renderer draws updated [confirmed]/[false_alarm] badge
        setPreviewVersions((prev) => ({
          ...prev,
          [selectedItem.id]: (prev[selectedItem.id] ?? 0) + 1,
        }));

        const label =
          nextStatus === "confirmed"
            ? "Confirmed"
            : nextStatus === "false_alarm"
              ? "Marked False Alarm"
              : "Reset to Pending";
        setReviewFeedback(`${label} & logged`);
        void fetchAuditLogs();
      } catch (err) {
        const msg =
          err instanceof ApiError
            ? err.detail
            : err instanceof Error
              ? err.message
              : "Failed to save analyst verdict.";
        setReviewError(msg);
      } finally {
        setSubmittingReview(false);
      }
    },
    [selectedItem, activeDetection, submittingReview, notesDraft, fetchAuditLogs]
  );

  // Atomic bulk cluster verdict update (Shift+C / Shift+F)
  const handleSubmitClusterReview = useCallback(
    async (nextStatus: ReviewStatus) => {
      if (
        !selectedItem ||
        !selectedItem.cluster_id ||
        (selectedItem.cluster_size ?? 1) <= 1 ||
        submittingReview
      ) {
        return;
      }

      setSubmittingReview(true);
      setReviewError(null);
      setReviewFeedback(null);

      try {
        const result = await reviewCluster(caseId, selectedItem.cluster_id, {
          review_status: nextStatus,
          analyst_notes: notesDraft.trim() ? notesDraft.trim() : null,
        });

        const updatedById = new Map(result.detections.map((d) => [d.id, d]));
        setEvidenceData((prev) => ({
          ...prev,
          items: prev.items.map((it) =>
            it.cluster_id !== selectedItem.cluster_id
              ? it
              : {
                  ...it,
                  detections: it.detections.map(
                    (d) => updatedById.get(d.id) ?? d
                  ),
                }
          ),
        }));

        setPreviewVersions((prev) => {
          const next = { ...prev };
          for (const itemId of result.affected_evidence_item_ids) {
            next[itemId] = (next[itemId] ?? 0) + 1;
          }
          return next;
        });

        const label =
          nextStatus === "confirmed"
            ? "Confirmed cluster"
            : nextStatus === "false_alarm"
              ? "Marked cluster false alarm"
              : "Reset cluster to pending";
        setReviewFeedback(`${label} (${result.updated_count} detections)`);
        showToast(
          "ok",
          `${label}: updated ${result.updated_count} detection${result.updated_count === 1 ? "" : "s"}`
        );
        void fetchAuditLogs();
      } catch (err) {
        const msg =
          err instanceof ApiError
            ? err.detail
            : err instanceof Error
              ? err.message
              : "Failed to bulk-review cluster.";
        setReviewError(msg);
      } finally {
        setSubmittingReview(false);
      }
    },
    [caseId, selectedItem, submittingReview, notesDraft, showToast, fetchAuditLogs]
  );

  // Keyboard item navigation (including seamless page boundary stepping)
  const totalPages = Math.max(1, Math.ceil(evidenceData.total / pageSize));

  const navigateNext = useCallback(() => {
    const items = evidenceData.items;
    if (items.length === 0) return;

    if (selectedIndex < 0) {
      setSelectedItemId(items[0].id);
      return;
    }
    if (selectedIndex < items.length - 1) {
      setSelectedItemId(items[selectedIndex + 1].id);
      return;
    }
    if (page < totalPages) {
      pendingSelectEdgeRef.current = "first";
      setPage((p) => p + 1);
    }
  }, [evidenceData.items, selectedIndex, page, totalPages]);

  const navigatePrev = useCallback(() => {
    const items = evidenceData.items;
    if (items.length === 0) return;

    if (selectedIndex < 0) {
      setSelectedItemId(items[0].id);
      return;
    }
    if (selectedIndex > 0) {
      setSelectedItemId(items[selectedIndex - 1].id);
      return;
    }
    if (page > 1) {
      pendingSelectEdgeRef.current = "last";
      setPage((p) => p - 1);
    }
  }, [evidenceData.items, selectedIndex, page]);

  // Global keyboard shortcuts (strictly disabled inside inputs/textareas/selects/modals)
  useEffect(() => {
    if (activeTab !== "triage" || lightboxOpen) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;

      const target = e.target as HTMLElement | null;
      if (target) {
        const tag = target.tagName.toLowerCase();
        if (
          tag === "input" ||
          tag === "textarea" ||
          tag === "select" ||
          target.isContentEditable
        ) {
          return;
        }
      }

      const key = e.key;
      if (e.shiftKey && (key === "C" || key === "c")) {
        if (
          selectedItem?.cluster_id &&
          (selectedItem.cluster_size ?? 1) > 1 &&
          !submittingReview
        ) {
          e.preventDefault();
          void handleSubmitClusterReview("confirmed");
        }
      } else if (e.shiftKey && (key === "F" || key === "f")) {
        if (
          selectedItem?.cluster_id &&
          (selectedItem.cluster_size ?? 1) > 1 &&
          !submittingReview
        ) {
          e.preventDefault();
          void handleSubmitClusterReview("false_alarm");
        }
      } else if (key === "ArrowRight" || key === "j" || key === "J") {
        e.preventDefault();
        navigateNext();
      } else if (key === "ArrowLeft" || key === "k" || key === "K") {
        e.preventDefault();
        navigatePrev();
      } else if (!e.shiftKey && (key === "c" || key === "C")) {
        if (activeDetection && !submittingReview) {
          e.preventDefault();
          void handleSubmitReview("confirmed");
        }
      } else if (!e.shiftKey && (key === "f" || key === "F")) {
        if (activeDetection && !submittingReview) {
          e.preventDefault();
          void handleSubmitReview("false_alarm");
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [
    activeTab,
    lightboxOpen,
    navigateNext,
    navigatePrev,
    selectedItem,
    activeDetection,
    submittingReview,
    handleSubmitReview,
    handleSubmitClusterReview,
  ]);

  const handleFiltersChange = (next: EvidenceFilters) => {
    setFilters(next);
    setPage(1);
  };

  const handleResetFilters = () => {
    setFilters(DEFAULT_EVIDENCE_FILTERS);
    setPage(1);
  };

  const handlePageSizeChange = (nextSize: number) => {
    setPageSize(nextSize);
    setPage(1);
  };

  if (caseLoading) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-3 bg-[#090b0f] text-xs text-zinc-400">
        <Loader2 className="h-6 w-6 animate-spin text-sky-400" />
        <span className="font-mono">Loading Case #{caseId}…</span>
      </div>
    );
  }

  if (caseError || !caseData) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-4 bg-[#090b0f] p-6 text-center">
        <div className="flex h-12 w-12 items-center justify-center rounded-full border border-red-500/40 bg-red-950/50 text-red-400">
          <AlertCircle className="h-6 w-6" />
        </div>
        <div>
          <h1 className="text-base font-semibold text-zinc-100">
            Unable to Open Forensic Case #{caseId}
          </h1>
          <p className="mt-1 font-mono text-xs text-red-300">
            {caseError || "Case not found"}
          </p>
        </div>
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 rounded border border-zinc-700 bg-zinc-900 px-3.5 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Back to Case Dashboard
        </Link>
      </div>
    );
  }

  const globalItemPosition =
    selectedIndex >= 0 ? (page - 1) * pageSize + selectedIndex + 1 : 0;

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[#090b0f]">
      {/* Workstation Top Bar */}
      <header className="shrink-0 border-b border-zinc-800/90 bg-[#0d1017]">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5">
          {/* Left: Back + Case Identity */}
          <div className="flex min-w-0 items-center gap-3">
            <Link
              href="/"
              className="inline-flex items-center gap-1.5 rounded border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 font-mono text-[11px] font-medium text-zinc-300 transition hover:border-zinc-600 hover:bg-zinc-800 hover:text-zinc-100"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              <span>Cases</span>
            </Link>

            <div className="hidden h-5 w-px bg-zinc-800 sm:block" />

            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <Shield className="hidden h-4 w-4 shrink-0 text-sky-400 sm:block" />
                <span className="font-mono text-xs font-semibold text-zinc-500">
                  #{caseData.id}
                </span>
                <h1 className="truncate text-sm font-bold text-zinc-100">
                  {caseData.name}
                </h1>
              </div>
              <div className="mt-0.5 flex flex-wrap items-center gap-2 font-mono text-[10px] text-zinc-400">
                <span>{caseData.investigator}</span>
                <span>·</span>
                <span
                  title={
                    fallbackFromProvider
                      ? `Fallback from ${fallbackFromProvider}`
                      : undefined
                  }
                  className={fallbackFromProvider ? "text-amber-300" : undefined}
                >
                  {activeProvider}
                </span>
                <span>·</span>
                <span>conf ≥ {caseData.confidence_threshold.toFixed(2)}</span>
                <span className="hidden items-center gap-1 md:inline-flex">
                  <span>·</span>
                  <Fingerprint className="h-3 w-3 text-zinc-500" />
                  <span title={caseData.model_sha256}>
                    model {formatShortSha(caseData.model_sha256, 10)}
                  </span>
                  <CopyButton
                    value={caseData.model_sha256}
                    title="Copy Stage 1 ONNX model SHA-256"
                    className="ml-0.5"
                  />
                </span>
              </div>
            </div>
          </div>

          {/* Right: View Tabs + Export Report Menu */}
          <div className="flex items-center gap-2.5">
            <div className="flex items-center rounded border border-zinc-800 bg-zinc-950 p-0.5">
              <button
                type="button"
                onClick={() => setActiveTab("triage")}
                className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 font-mono text-[11px] font-semibold transition ${
                  activeTab === "triage"
                    ? "bg-zinc-800 text-zinc-100"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <SlidersHorizontal className="h-3.5 w-3.5" />
                <span>Triage</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setActiveTab("audit");
                  void fetchAuditLogs();
                }}
                className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 font-mono text-[11px] font-semibold transition ${
                  activeTab === "audit"
                    ? "bg-zinc-800 text-zinc-100"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <ScrollText className="h-3.5 w-3.5" />
                <span>Audit Log</span>
                <span className="rounded bg-zinc-900 px-1 py-0.5 text-[10px] text-zinc-400 tabular-nums">
                  {auditLogs.length}
                </span>
              </button>
            </div>

            <ExportReportMenu
              caseId={caseId}
              onExported={(fmt, filename) => {
                showToast("ok", `Downloaded ${fmt.toUpperCase()} report: ${filename}`);
                void fetchAuditLogs();
              }}
              onError={(msg) => showToast("error", msg)}
            />
          </div>
        </div>
      </header>

      {/* Live Scan Telemetry Bar */}
      <div className="shrink-0">
        <ScanTelemetryBar
          status={effectiveStatus}
          progress={progress}
          connectionState={connectionState}
          activeProvider={activeProvider}
          fallbackFromProvider={fallbackFromProvider}
          stage2Active={stage2Active}
          stage2ModelSha256={stage2ModelSha256}
          actionPending={scanActionPending}
          actionError={scanActionError}
          onStart={() => void handleScanControl("start")}
          onPause={() => void handleScanControl("pause")}
          onResume={() => void handleScanControl("resume")}
        />
      </div>

      {/* Main Content Area */}
      {activeTab === "triage" ? (
        <>
          {/* Evidence Filter Bar */}
          <div className="shrink-0">
            <EvidenceFilterBar
              filters={filters}
              availableClasses={availableStage1Classes}
              availableSubtypes={observedSubtypes}
              totalMatching={evidenceData.total}
              loading={evidenceLoading}
              onChange={handleFiltersChange}
              onReset={handleResetFilters}
            />
          </div>

          {evidenceError && (
            <div className="flex shrink-0 items-center gap-2 border-b border-red-500/35 bg-red-950/40 px-4 py-1.5 font-mono text-[11px] text-red-200">
              <AlertCircle className="h-3.5 w-3.5 shrink-0 text-red-400" />
              <span>{evidenceError}</span>
            </div>
          )}

          {/* Split-Pane Evidence Triage Workspace */}
          <div className="grid min-h-0 flex-1 grid-cols-1 overflow-hidden lg:grid-cols-[360px_1fr] xl:grid-cols-[410px_1fr]">
            <EvidenceQueuePane
              items={evidenceData.items}
              total={evidenceData.total}
              page={page}
              pageSize={pageSize}
              loading={evidenceLoading}
              selectedItemId={selectedItemId}
              previewVersions={previewVersions}
              onSelectItem={(item) => setSelectedItemId(item.id)}
              onPageChange={setPage}
              onPageSizeChange={handlePageSizeChange}
            />

            <EvidenceInspectorPane
              item={selectedItem}
              stage2Active={stage2Active}
              selectedDetectionId={selectedDetectionId}
              onSelectDetection={setSelectedDetectionId}
              previewVersion={
                selectedItem ? previewVersions[selectedItem.id] : undefined
              }
              notesDraft={notesDraft}
              onNotesDraftChange={setNotesDraft}
              submittingReview={submittingReview}
              reviewFeedback={reviewFeedback}
              reviewError={reviewError}
              onSubmitReview={(st) => void handleSubmitReview(st)}
              onSubmitClusterReview={(st) => void handleSubmitClusterReview(st)}
              onLightboxChange={setLightboxOpen}
            />
          </div>

          {/* Subtle Persistent Keyboard Shortcut Legend Bar */}
          <footer className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-t border-zinc-800/90 bg-[#0b0e14] px-4 py-1.5 font-mono text-[11px] text-zinc-400">
            <div className="flex flex-wrap items-center gap-3">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                Shortcuts
              </span>
              <span className="inline-flex items-center gap-1">
                <kbd className="rounded border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300">
                  C
                </kbd>
                <span>Confirm</span>
              </span>
              <span className="inline-flex items-center gap-1">
                <kbd className="rounded border border-orange-500/40 bg-orange-500/10 px-1.5 py-0.5 text-[10px] font-semibold text-orange-300">
                  F
                </kbd>
                <span>False Alarm</span>
              </span>
              <span className="inline-flex items-center gap-1">
                <kbd className="rounded border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300">
                  Shift+C
                </kbd>
                <span>Confirm Cluster</span>
              </span>
              <span className="inline-flex items-center gap-1">
                <kbd className="rounded border border-orange-500/35 bg-orange-500/10 px-1.5 py-0.5 text-[10px] font-semibold text-orange-300">
                  Shift+F
                </kbd>
                <span>False Alarm Cluster</span>
              </span>
              <span className="inline-flex items-center gap-1">
                <kbd className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 text-[10px] font-semibold text-zinc-200">
                  J
                </kbd>
                <span className="text-zinc-600">/</span>
                <kbd className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 text-[10px] font-semibold text-zinc-200">
                  →
                </kbd>
                <span>Next</span>
              </span>
              <span className="inline-flex items-center gap-1">
                <kbd className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 text-[10px] font-semibold text-zinc-200">
                  K
                </kbd>
                <span className="text-zinc-600">/</span>
                <kbd className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 text-[10px] font-semibold text-zinc-200">
                  ←
                </kbd>
                <span>Previous</span>
              </span>
            </div>

            <div className="flex items-center gap-3 text-[10px] text-zinc-500 tabular-nums">
              {globalItemPosition > 0 && (
                <span>
                  Item{" "}
                  <strong className="text-zinc-300">{globalItemPosition}</strong>{" "}
                  of{" "}
                  <strong className="text-zinc-300">
                    {evidenceData.total.toLocaleString()}
                  </strong>
                </span>
              )}
              <span className="hidden sm:inline">
                Read-Only Custody · Shortcuts paused in text fields
              </span>
            </div>
          </footer>
        </>
      ) : (
        <AuditLogPanel
          logs={auditLogs}
          loading={auditLoading}
          onRefresh={() => void fetchAuditLogs()}
        />
      )}

      {/* Toast Notification */}
      {toast && (
        <div
          role="status"
          className={`fixed right-4 bottom-10 z-50 flex items-center gap-2 rounded-md border px-3.5 py-2 font-mono text-xs shadow-xl ${
            toast.kind === "ok"
              ? "border-emerald-500/50 bg-emerald-950/90 text-emerald-200"
              : "border-red-500/50 bg-red-950/90 text-red-200"
          }`}
        >
          {toast.kind === "ok" ? (
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          ) : (
            <AlertCircle className="h-4 w-4 text-red-400" />
          )}
          <span>{toast.text}</span>
        </div>
      )}
    </div>
  );
}
