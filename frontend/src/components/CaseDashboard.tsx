"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  Activity,
  AlertCircle,
  ArrowRight,
  Database,
  ExternalLink,
  FolderSearch,
  HardDrive,
  Loader2,
  Plus,
  RefreshCw,
  Search,
  Shield,
  ShieldAlert,
  Trash2,
  WifiOff,
  X,
} from "lucide-react";
import {
  API_BASE_URL,
  ApiError,
  deleteCase,
  getHealth,
  listCases,
  searchByHash,
  searchBySimilarDhash,
  type Case,
  type CrossCaseMatchItem,
  type HealthResponse,
} from "@/lib/api";
import { formatShortSha, formatTimestamp, getPathBasename } from "@/lib/format";
import { CopyButton } from "./CopyButton";
import { NewCaseModal } from "./NewCaseModal";
import { CaseStatusBadge } from "./StatusBadges";

export function CaseDashboard() {
  const router = useRouter();
  const [cases, setCases] = useState<Case[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [modalOpen, setModalOpen] = useState(false);
  const [statusFilter, setStatusFilter] = useState<string>("all");

  // Global cross-case hash / dHash search state
  const [searchMode, setSearchMode] = useState<"sha256" | "dhash">("sha256");
  const [searchQuery, setSearchQuery] = useState("");
  const [searchMaxDist, setSearchMaxDist] = useState(6);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [searchResults, setSearchResults] = useState<CrossCaseMatchItem[] | null>(
    null
  );

  // Delete case confirmation modal state
  const [deleteTarget, setDeleteTarget] = useState<Case | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const fetchDashboard = useCallback(async (isSilent = false) => {
    if (!isSilent) {
      setRefreshing(true);
    }
    try {
      const [healthRes, casesRes] = await Promise.all([
        getHealth(),
        listCases(),
      ]);
      setHealth(healthRes);
      setCases(casesRes);
      setError(null);
    } catch (err) {
      setHealth(null);
      if (err instanceof ApiError) {
        setError(err.detail);
      } else if (err instanceof Error) {
        setError(err.message);
      } else {
        setError("Failed to fetch cases from FastAPI backend.");
      }
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void fetchDashboard(false);
  }, [fetchDashboard]);

  // Keep live counts updated on the dashboard while any case is actively scanning
  const hasRunningCase = useMemo(
    () => cases.some((c) => c.status === "running"),
    [cases]
  );

  useEffect(() => {
    if (!hasRunningCase) return;
    const timer = window.setInterval(() => {
      void fetchDashboard(true);
    }, 3000);
    return () => window.clearInterval(timer);
  }, [hasRunningCase, fetchDashboard]);

  const metrics = useMemo(() => {
    let active = 0;
    let scanned = 0;
    let flagged = 0;
    for (const c of cases) {
      if (c.status === "running") active += 1;
      scanned += c.total_files_scanned;
      flagged += c.total_flagged;
    }
    return {
      totalCases: cases.length,
      activeScans: active,
      totalScanned: scanned,
      totalFlagged: flagged,
    };
  }, [cases]);

  const filteredCases = useMemo(() => {
    if (statusFilter === "all") return cases;
    return cases.filter((c) => c.status === statusFilter);
  }, [cases, statusFilter]);

  const handleGlobalSearch = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const q = searchQuery.trim();
    if (!q) {
      setSearchResults(null);
      setSearchError(null);
      return;
    }
    setSearching(true);
    setSearchError(null);
    try {
      const results =
        searchMode === "sha256"
          ? await searchByHash(q)
          : await searchBySimilarDhash(q, searchMaxDist);
      setSearchResults(results);
    } catch (err) {
      setSearchResults(null);
      setSearchError(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Cross-case search failed."
      );
    } finally {
      setSearching(false);
    }
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    setDeleteError(null);
    try {
      await deleteCase(deleteTarget.id);
      setDeleteTarget(null);
      await fetchDashboard(true);
    } catch (err) {
      setDeleteError(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Failed to delete case."
      );
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col bg-[#090b0f]">
      {/* Top Workstation Header */}
      <header className="sticky top-0 z-30 border-b border-zinc-800/90 bg-[#0d1017]/95 backdrop-blur-xs">
        <div className="mx-auto flex max-w-[1600px] items-center justify-between gap-4 px-5 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-md border border-sky-500/40 bg-sky-500/10 text-sky-400">
              <Shield className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-bold tracking-wide text-zinc-100 uppercase">
                  Forensic Vision AI
                </h1>
                <span className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
                  Offline · Read-Only
                </span>
              </div>
              <p className="text-[11px] text-zinc-400">
                Digital Forensic Visual Triage Workstation — Case Registry &amp;
                Chain-of-Custody
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {/* Backend Status Pill */}
            <div
              title={`FastAPI endpoint: ${API_BASE_URL}`}
              className={`hidden items-center gap-1.5 rounded border px-2.5 py-1 font-mono text-[11px] sm:inline-flex ${
                health
                  ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
                  : "border-red-500/40 bg-red-500/10 text-red-300"
              }`}
            >
              {health ? (
                <>
                  <span className="h-2 w-2 rounded-full bg-emerald-400" />
                  <span>API v{health.version}</span>
                </>
              ) : (
                <>
                  <WifiOff className="h-3.5 w-3.5" />
                  <span>API OFFLINE</span>
                </>
              )}
            </div>

            <button
              type="button"
              onClick={() => void fetchDashboard(false)}
              disabled={refreshing}
              className="inline-flex items-center gap-1.5 rounded border border-zinc-700/80 bg-zinc-900 px-2.5 py-1.5 text-xs font-medium text-zinc-300 transition hover:border-zinc-500 hover:bg-zinc-800 hover:text-zinc-100 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${refreshing ? "animate-spin" : ""}`}
              />
              <span className="hidden sm:inline">Refresh</span>
            </button>

            <button
              type="button"
              onClick={() => setModalOpen(true)}
              className="inline-flex items-center gap-1.5 rounded border border-sky-400/50 bg-sky-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-sky-500"
            >
              <Plus className="h-3.5 w-3.5" />
              New Case
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto flex w-full max-w-[1600px] flex-1 flex-col gap-5 px-5 py-5">
        {/* Backend connection error banner */}
        {error && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-red-500/40 bg-red-950/40 px-4 py-3 text-xs text-red-200">
            <div className="flex items-start gap-2.5">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
              <div>
                <p className="font-semibold text-red-100">
                  Backend Connection Unavailable
                </p>
                <p className="mt-0.5 font-mono text-[11px] text-red-300/90">
                  {error}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => void fetchDashboard(false)}
              className="rounded border border-red-500/50 bg-red-900/50 px-3 py-1.5 font-mono text-[11px] font-semibold text-red-100 transition hover:bg-red-800/70"
            >
              Retry Connection
            </button>
          </div>
        )}

        {/* Workstation KPI Strip */}
        <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="rounded-md border border-zinc-800/90 bg-[#0f131b] px-4 py-3">
            <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              <span>Total Cases</span>
              <Database className="h-3.5 w-3.5 text-zinc-500" />
            </div>
            <div className="mt-1.5 font-mono text-2xl font-bold text-zinc-100 tabular-nums">
              {metrics.totalCases}
            </div>
          </div>

          <div className="rounded-md border border-zinc-800/90 bg-[#0f131b] px-4 py-3">
            <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              <span>Active Scans</span>
              <Activity
                className={`h-3.5 w-3.5 ${
                  metrics.activeScans > 0 ? "text-sky-400" : "text-zinc-500"
                }`}
              />
            </div>
            <div className="mt-1.5 font-mono text-2xl font-bold text-sky-300 tabular-nums">
              {metrics.activeScans}
            </div>
          </div>

          <div className="rounded-md border border-zinc-800/90 bg-[#0f131b] px-4 py-3">
            <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              <span>Artifacts Scanned</span>
              <HardDrive className="h-3.5 w-3.5 text-zinc-500" />
            </div>
            <div className="mt-1.5 font-mono text-2xl font-bold text-zinc-100 tabular-nums">
              {metrics.totalScanned.toLocaleString()}
            </div>
          </div>

          <div className="rounded-md border border-zinc-800/90 bg-[#0f131b] px-4 py-3">
            <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              <span>Total Flagged</span>
              <ShieldAlert
                className={`h-3.5 w-3.5 ${
                  metrics.totalFlagged > 0 ? "text-red-400" : "text-zinc-500"
                }`}
              />
            </div>
            <div
              className={`mt-1.5 font-mono text-2xl font-bold tabular-nums ${
                metrics.totalFlagged > 0 ? "text-red-400" : "text-zinc-100"
              }`}
            >
              {metrics.totalFlagged.toLocaleString()}
            </div>
          </div>
        </section>

        {/* Global Cross-Case Hash / dHash Search Bar */}
        <section className="rounded-md border border-zinc-800/90 bg-[#0f131b] p-3.5">
          <form
            onSubmit={handleGlobalSearch}
            className="flex flex-wrap items-center gap-2.5"
          >
            <div className="flex items-center gap-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
              <Search className="h-3.5 w-3.5 text-sky-400" />
              <span>Cross-Case Intel</span>
            </div>

            <div className="flex items-center rounded border border-zinc-800 bg-zinc-950 p-0.5 font-mono text-[10px]">
              <button
                type="button"
                onClick={() => {
                  setSearchMode("sha256");
                  setSearchError(null);
                }}
                className={`rounded px-2 py-1 font-semibold uppercase transition ${
                  searchMode === "sha256"
                    ? "bg-sky-500/20 text-sky-300"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                SHA-256
              </button>
              <button
                type="button"
                onClick={() => {
                  setSearchMode("dhash");
                  setSearchError(null);
                }}
                className={`rounded px-2 py-1 font-semibold uppercase transition ${
                  searchMode === "dhash"
                    ? "bg-cyan-500/20 text-cyan-200"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                dHash Similar
              </button>
            </div>

            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder={
                searchMode === "sha256"
                  ? "Search full SHA-256 or ≥ 8-char hex prefix across all cases…"
                  : "Search 16-char perceptual dHash across all cases…"
              }
              className="min-w-[240px] flex-1 rounded border border-zinc-800 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100 placeholder-zinc-600 focus:border-sky-500 focus:outline-none"
            />

            {searchMode === "dhash" && (
              <select
                aria-label="Maximum Hamming distance"
                value={searchMaxDist}
                onChange={(e) => setSearchMaxDist(Number(e.target.value))}
                className="rounded border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-[11px] text-zinc-200 focus:border-cyan-500 focus:outline-none"
              >
                <option value={0}>Exact (Δ=0)</option>
                <option value={4}>Strict (Δ≤4)</option>
                <option value={6}>Default (Δ≤6)</option>
                <option value={10}>Broad (Δ≤10)</option>
              </select>
            )}

            <button
              type="submit"
              disabled={searching}
              className="inline-flex items-center gap-1.5 rounded border border-sky-500/45 bg-sky-600/25 px-3 py-1.5 font-mono text-[11px] font-semibold text-sky-200 transition hover:bg-sky-600/35 disabled:opacity-50"
            >
              {searching ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Search className="h-3.5 w-3.5" />
              )}
              Search
            </button>

            {(searchResults !== null || searchError) && (
              <button
                type="button"
                onClick={() => {
                  setSearchQuery("");
                  setSearchResults(null);
                  setSearchError(null);
                }}
                className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1.5 font-mono text-[11px] text-zinc-400 hover:text-zinc-200"
              >
                Clear
              </button>
            )}
          </form>

          {searchError && (
            <p className="mt-2 font-mono text-[11px] text-red-400">
              {searchError}
            </p>
          )}

          {searchResults !== null && (
            <div className="mt-3 border-t border-zinc-800/80 pt-2.5">
              <div className="mb-2 flex items-center justify-between font-mono text-[11px] text-zinc-400">
                <span>
                  Found{" "}
                  <strong className="text-zinc-100">
                    {searchResults.length}
                  </strong>{" "}
                  artifact{searchResults.length === 1 ? "" : "s"} across cases
                </span>
              </div>
              {searchResults.length === 0 ? (
                <p className="font-mono text-xs text-zinc-500">
                  No matching evidence artifacts found across registered cases.
                </p>
              ) : (
                <div className="max-h-56 space-y-1.5 overflow-y-auto">
                  {searchResults.map((m) => (
                    <div
                      key={`${m.case_id}-${m.evidence_item_id}`}
                      className="flex flex-wrap items-center justify-between gap-2 rounded border border-zinc-800 bg-zinc-950/80 px-3 py-1.5 font-mono text-[11px]"
                    >
                      <div className="flex min-w-0 flex-wrap items-center gap-2">
                        <span className="font-semibold text-sky-300">
                          Case #{m.case_id}: {m.case_name}
                        </span>
                        <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-300">
                          #{m.evidence_item_id}
                        </span>
                        {m.hamming_distance !== null &&
                          searchMode === "dhash" && (
                            <span className="rounded border border-cyan-500/40 bg-cyan-500/15 px-1.5 py-0.5 text-[10px] text-cyan-200">
                              Δ={m.hamming_distance}
                            </span>
                          )}
                        <code className="truncate text-[10px] text-zinc-400">
                          {m.archive_member || getPathBasename(m.source_path)}
                        </code>
                        <code className="text-[10px] text-emerald-400/80">
                          {formatShortSha(m.sha256, 12)}
                        </code>
                        {m.top_class && (
                          <span className="rounded border border-red-500/40 bg-red-500/15 px-1.5 py-0.5 text-[10px] text-red-300 uppercase">
                            {m.top_class}{" "}
                            {m.top_conf !== null
                              ? `${(m.top_conf * 100).toFixed(0)}%`
                              : ""}
                          </span>
                        )}
                      </div>
                      <Link
                        href={`/cases/${m.case_id}`}
                        className="inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-[10px] text-zinc-200 transition hover:border-sky-500/60 hover:text-sky-200"
                      >
                        Open
                        <ExternalLink className="h-2.5 w-2.5" />
                      </Link>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </section>

        {/* Cases Table Panel */}
        <section className="flex flex-1 flex-col overflow-hidden rounded-md border border-zinc-800/90 bg-[#0f131b]">
          {/* Table Toolbar */}
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-4 py-2.5">
            <div className="flex items-center gap-2">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-200">
                Forensic Cases
              </h2>
              <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[11px] text-zinc-400 tabular-nums">
                {filteredCases.length}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-1">
              {(["all", "running", "paused", "completed", "created", "failed"] as const).map(
                (st) => (
                  <button
                    key={st}
                    type="button"
                    onClick={() => setStatusFilter(st)}
                    className={`rounded px-2 py-1 font-mono text-[10px] font-semibold uppercase tracking-wider transition ${
                      statusFilter === st
                        ? "border border-sky-500/50 bg-sky-500/15 text-sky-300"
                        : "border border-transparent text-zinc-400 hover:bg-zinc-800/80 hover:text-zinc-200"
                    }`}
                  >
                    {st}
                  </button>
                )
              )}
            </div>
          </div>

          {loading ? (
            <div className="flex flex-1 flex-col items-center justify-center gap-2 py-20 text-xs text-zinc-400">
              <RefreshCw className="h-5 w-5 animate-spin text-sky-400" />
              <span className="font-mono">Loading forensic case registry…</span>
            </div>
          ) : filteredCases.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center gap-3 px-6 py-20 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-full border border-zinc-800 bg-zinc-900 text-zinc-500">
                <FolderSearch className="h-6 w-6" />
              </div>
              <div>
                <p className="text-sm font-semibold text-zinc-200">
                  {cases.length === 0
                    ? "No forensic cases registered yet"
                    : `No cases matching status "${statusFilter}"`}
                </p>
                <p className="mt-1 max-w-md text-xs text-zinc-400">
                  {cases.length === 0
                    ? "Create a new case and point it at a local evidence directory (or use the built-in demo fixtures) to begin strictly read-only visual triage."
                    : "Clear the status filter to view all registered cases."}
                </p>
              </div>
              {cases.length === 0 ? (
                <button
                  type="button"
                  onClick={() => setModalOpen(true)}
                  className="mt-1 inline-flex items-center gap-1.5 rounded border border-sky-400/50 bg-sky-600 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-sky-500"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Create First Case
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => setStatusFilter("all")}
                  className="mt-1 rounded border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
                >
                  Show All Cases
                </button>
              )}
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-zinc-800 bg-[#0b0e14] font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                    <th className="px-4 py-2.5">Case / Investigator</th>
                    <th className="px-3 py-2.5">Status</th>
                    <th className="px-3 py-2.5">Target Evidence Path</th>
                    <th className="px-3 py-2.5 text-right">Scanned</th>
                    <th className="px-3 py-2.5 text-right">Flagged</th>
                    <th className="px-3 py-2.5">Model SHA-256 / Config</th>
                    <th className="px-3 py-2.5">Created (UTC)</th>
                    <th className="px-4 py-2.5 text-right">Workspace</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-800/70">
                  {filteredCases.map((c) => (
                    <tr
                      key={c.id}
                      onClick={() => router.push(`/cases/${c.id}`)}
                      className="group cursor-pointer transition hover:bg-zinc-800/45"
                    >
                      <td className="px-4 py-3 align-top">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-[11px] font-semibold text-zinc-500">
                            #{c.id}
                          </span>
                          <span className="font-semibold text-zinc-100 group-hover:text-sky-300">
                            {c.name}
                          </span>
                        </div>
                        <div className="mt-0.5 text-[11px] text-zinc-400">
                          {c.investigator}
                        </div>
                      </td>

                      <td className="px-3 py-3 align-top whitespace-nowrap">
                        <CaseStatusBadge status={c.status} />
                      </td>

                      <td className="max-w-[320px] px-3 py-3 align-top">
                        <div className="flex items-center gap-1.5">
                          <code
                            title={c.target_path}
                            className="block truncate font-mono text-[11px] text-zinc-300"
                          >
                            {c.target_path}
                          </code>
                          <CopyButton
                            value={c.target_path}
                            title="Copy target path"
                            className="opacity-0 transition group-hover:opacity-100"
                          />
                        </div>
                      </td>

                      <td className="px-3 py-3 text-right align-top font-mono text-xs font-medium text-zinc-200 tabular-nums">
                        {c.total_files_scanned.toLocaleString()}
                      </td>

                      <td className="px-3 py-3 text-right align-top font-mono text-xs font-bold tabular-nums">
                        <span
                          className={
                            c.total_flagged > 0
                              ? "rounded border border-red-500/35 bg-red-500/15 px-1.5 py-0.5 text-red-300"
                              : "text-zinc-500"
                          }
                        >
                          {c.total_flagged.toLocaleString()}
                        </span>
                      </td>

                      <td className="px-3 py-3 align-top">
                        <div className="flex items-center gap-1.5">
                          <code
                            title={c.model_sha256}
                            className="rounded bg-zinc-900 px-1.5 py-0.5 font-mono text-[11px] text-zinc-300"
                          >
                            {formatShortSha(c.model_sha256, 14)}
                          </code>
                          <CopyButton
                            value={c.model_sha256}
                            title="Copy full model SHA-256"
                          />
                        </div>
                        <div className="mt-1 flex items-center gap-2 font-mono text-[10px] text-zinc-500">
                          <span>{c.provider.replace("ExecutionProvider", "")}</span>
                          <span>·</span>
                          <span>conf ≥ {c.confidence_threshold.toFixed(2)}</span>
                        </div>
                      </td>

                      <td className="px-3 py-3 align-top font-mono text-[11px] whitespace-nowrap text-zinc-400 tabular-nums">
                        {formatTimestamp(c.created_at)}
                      </td>

                      <td className="px-4 py-3 text-right align-top whitespace-nowrap">
                        <div className="inline-flex items-center gap-1.5">
                          <Link
                            href={`/cases/${c.id}`}
                            onClick={(e) => e.stopPropagation()}
                            className="inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 font-mono text-[11px] font-medium text-zinc-200 transition group-hover:border-sky-500/50 group-hover:bg-sky-500/15 group-hover:text-sky-200"
                          >
                            Open
                            <ArrowRight className="h-3 w-3" />
                          </Link>
                          <button
                            type="button"
                            disabled={c.status === "running"}
                            title={
                              c.status === "running"
                                ? "Pause active scan before deleting case"
                                : `Delete Case #${c.id}`
                            }
                            onClick={(e) => {
                              e.stopPropagation();
                              setDeleteError(null);
                              setDeleteTarget(c);
                            }}
                            className="inline-flex items-center justify-center rounded border border-zinc-800 bg-zinc-950 p-1.5 text-zinc-500 transition hover:border-red-500/50 hover:bg-red-950/50 hover:text-red-300 disabled:cursor-not-allowed disabled:opacity-35"
                            aria-label={`Delete case ${c.name}`}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </main>

      <NewCaseModal
        open={modalOpen}
        onClose={() => setModalOpen(false)}
        onCreated={() => void fetchDashboard(true)}
      />

      {/* Delete Case Confirmation Modal */}
      {deleteTarget && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs"
          onClick={() => {
            if (!deleting) setDeleteTarget(null);
          }}
        >
          <div
            role="dialog"
            aria-modal="true"
            className="w-full max-w-md rounded-lg border border-red-500/40 bg-[#11151d] p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-2 text-red-300">
                <Trash2 className="h-4 w-4" />
                <h3 className="font-mono text-xs font-bold uppercase tracking-wider">
                  Delete Forensic Case #{deleteTarget.id}
                </h3>
              </div>
              <button
                type="button"
                disabled={deleting}
                onClick={() => setDeleteTarget(null)}
                className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <p className="mt-3 text-xs leading-relaxed text-zinc-300">
              Permanently delete{" "}
              <strong className="text-zinc-100">{deleteTarget.name}</strong> and
              all associated SQLite evidence records, detections, and audit
              logs? Source files on disk are{" "}
              <strong className="text-emerald-300">never</strong> touched.
            </p>

            {deleteError && (
              <div className="mt-3 rounded border border-red-500/45 bg-red-950/50 px-3 py-2 font-mono text-[11px] text-red-200">
                {deleteError}
              </div>
            )}

            <div className="mt-4 flex items-center justify-end gap-2">
              <button
                type="button"
                disabled={deleting}
                onClick={() => setDeleteTarget(null)}
                className="rounded border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={deleting}
                onClick={() => void handleConfirmDelete()}
                className="inline-flex items-center gap-1.5 rounded border border-red-500/60 bg-red-600 px-3.5 py-1.5 font-mono text-xs font-semibold text-white transition hover:bg-red-500 disabled:opacity-50"
              >
                {deleting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Trash2 className="h-3.5 w-3.5" />
                )}
                Delete Case
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
