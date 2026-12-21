"use client";

import {
  AlertTriangle,
  Cpu,
  FileSearch,
  Gauge,
  Loader2,
  Pause,
  Play,
  Radio,
  RotateCw,
  ShieldAlert,
  Wifi,
  WifiOff,
} from "lucide-react";
import type { CaseStatus, ScanProgressEvent } from "@/lib/api";
import type { TelemetryConnectionState } from "@/hooks/useScanTelemetry";
import { CaseStatusBadge } from "./StatusBadges";

interface ScanTelemetryBarProps {
  status: CaseStatus;
  progress: ScanProgressEvent | null;
  connectionState: TelemetryConnectionState;
  activeProvider: string;
  fallbackFromProvider?: string | null;
  stage2Active?: boolean;
  stage2ModelSha256?: string | null;
  actionPending: "start" | "pause" | "resume" | null;
  actionError: string | null;
  onStart: () => void;
  onPause: () => void;
  onResume: () => void;
}

export function ScanTelemetryBar({
  status,
  progress,
  connectionState,
  activeProvider,
  fallbackFromProvider,
  stage2Active = false,
  stage2ModelSha256,
  actionPending,
  actionError,
  onStart,
  onPause,
  onResume,
}: ScanTelemetryBarProps) {
  const scanned = progress?.total_files_scanned ?? 0;
  const flagged = progress?.total_flagged ?? 0;
  const skipped = progress?.skipped_existing ?? 0;
  const throughput = progress?.throughput_fps ?? 0;
  const currentFile = progress?.current_file ?? null;
  const scanError = progress?.error ?? null;

  const isRunning = status === "running";
  const isBusy = actionPending !== null;

  const connPill =
    connectionState === "live"
      ? {
          icon: <Wifi className="h-3 w-3 text-emerald-400" />,
          label: "WS LIVE",
          cls: "border-emerald-500/35 bg-emerald-500/10 text-emerald-300",
        }
      : connectionState === "polling"
        ? {
            icon: <Radio className="h-3 w-3 text-amber-400" />,
            label: "POLLING",
            cls: "border-amber-500/35 bg-amber-500/10 text-amber-300",
          }
        : connectionState === "reconnecting"
          ? {
              icon: <WifiOff className="h-3 w-3 text-amber-400" />,
              label: "RECONNECTING",
              cls: "border-amber-500/35 bg-amber-500/10 text-amber-300",
            }
          : {
              icon: <Loader2 className="h-3 w-3 animate-spin text-sky-400" />,
              label: "CONNECTING",
              cls: "border-sky-500/35 bg-sky-500/10 text-sky-300",
            };

  return (
    <div className="border-b border-zinc-800/90 bg-[#0d1118]">
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2">
        {/* Left: Status + Live Telemetry Counters */}
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <CaseStatusBadge status={status} />
            <span
              title="Real-time telemetry transport (WebSocket with automatic polling fallback)"
              className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold tracking-wider ${connPill.cls}`}
            >
              {connPill.icon}
              {connPill.label}
            </span>
          </div>

          <div className="hidden h-4 w-px bg-zinc-800 sm:block" />

          {/* Metrics */}
          <div className="flex flex-wrap items-center gap-4 font-mono text-xs tabular-nums">
            <div className="flex items-center gap-1.5">
              <FileSearch className="h-3.5 w-3.5 text-zinc-500" />
              <span className="text-[10px] uppercase text-zinc-500">
                Scanned
              </span>
              <span className="font-semibold text-zinc-100">
                {scanned.toLocaleString()}
              </span>
              {skipped > 0 && (
                <span
                  title="Previously checkpointed items skipped on resume"
                  className="rounded bg-zinc-800 px-1 py-0.5 text-[10px] text-zinc-400"
                >
                  +{skipped} chkpt
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5">
              <ShieldAlert
                className={`h-3.5 w-3.5 ${
                  flagged > 0 ? "text-red-400" : "text-zinc-500"
                }`}
              />
              <span className="text-[10px] uppercase text-zinc-500">
                Flagged
              </span>
              <span
                className={`font-bold ${
                  flagged > 0 ? "text-red-400" : "text-zinc-300"
                }`}
              >
                {flagged.toLocaleString()}
              </span>
            </div>

            <div className="flex items-center gap-1.5">
              <Gauge
                className={`h-3.5 w-3.5 ${
                  isRunning ? "text-sky-400" : "text-zinc-500"
                }`}
              />
              <span className="text-[10px] uppercase text-zinc-500">Rate</span>
              <span className="font-semibold text-sky-300">
                {throughput.toFixed(1)}{" "}
                <span className="text-[10px] font-normal text-zinc-500">
                  files/s
                </span>
              </span>
            </div>

            <div
              title={
                fallbackFromProvider
                  ? `Requested ${fallbackFromProvider} was unavailable; active execution provider fell back to ${activeProvider}`
                  : `Active ONNX Runtime execution provider: ${activeProvider}`
              }
              className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] font-semibold ${
                fallbackFromProvider
                  ? "border-amber-500/45 bg-amber-500/15 text-amber-200"
                  : "border-zinc-700/80 bg-zinc-900 text-zinc-300"
              }`}
            >
              <Cpu className="h-3 w-3 shrink-0" />
              <span>{activeProvider.replace("ExecutionProvider", "")}</span>
              {fallbackFromProvider && (
                <span className="font-normal text-amber-300/90">
                  (fallback from {fallbackFromProvider.replace("ExecutionProvider", "")})
                </span>
              )}
            </div>

            <div
              title={
                stage2Active
                  ? `Stage 2 ONNX classifier active${stage2ModelSha256 ? ` (SHA-256: ${stage2ModelSha256})` : ""}`
                  : "Stage 2 classifier inactive (place models/stage2/best.onnx + labels.json to activate)"
              }
              className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] font-semibold ${
                stage2Active
                  ? "border-fuchsia-500/45 bg-fuchsia-500/15 text-fuchsia-200"
                  : "border-zinc-800 bg-zinc-950 text-zinc-500"
              }`}
            >
              <span>{stage2Active ? "Stage 2 Active" : "Stage 2 Inactive"}</span>
            </div>
          </div>
        </div>

        {/* Center/Flex: Current File Path */}
        <div className="min-w-[200px] flex-1 overflow-hidden">
          <div className="flex items-center gap-2 rounded border border-zinc-800/80 bg-zinc-950/80 px-2.5 py-1">
            <span className="shrink-0 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
              {isRunning ? "Scanning:" : "Target:"}
            </span>
            <code
              title={currentFile || undefined}
              className={`block truncate font-mono text-[11px] ${
                isRunning ? "text-sky-300" : "text-zinc-500"
              }`}
            >
              {currentFile ||
                (isRunning
                  ? "Initializing ONNX Runtime session & discovering files…"
                  : status === "completed"
                    ? "Scan complete — all discovered artifacts checkpointed"
                    : status === "paused"
                      ? "Paused at SQLite checkpoint — ready to resume"
                      : status === "failed"
                        ? "Scan terminated with error"
                        : "Ready to start read-only scan")}
            </code>
          </div>
        </div>

        {/* Right: Start / Pause / Resume Controls */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={isRunning || isBusy}
            onClick={onStart}
            title="Start read-only scan (POST /scan/start)"
            className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-mono text-[11px] font-semibold transition disabled:cursor-not-allowed disabled:opacity-40 ${
              status === "created"
                ? "border-sky-400/50 bg-sky-600 text-white hover:bg-sky-500"
                : "border-zinc-700 bg-zinc-900 text-zinc-200 hover:border-zinc-500 hover:bg-zinc-800"
            }`}
          >
            {actionPending === "start" ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Play className="h-3 w-3 fill-current" />
            )}
            Start
          </button>

          <button
            type="button"
            disabled={!isRunning || isBusy}
            onClick={onPause}
            title="Checkpoint and pause active scan (POST /scan/pause)"
            className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-mono text-[11px] font-semibold transition disabled:cursor-not-allowed disabled:opacity-40 ${
              isRunning
                ? "border-amber-500/60 bg-amber-500/20 text-amber-200 hover:bg-amber-500/30"
                : "border-zinc-700 bg-zinc-900 text-zinc-400"
            }`}
          >
            {actionPending === "pause" ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Pause className="h-3 w-3 fill-current" />
            )}
            Pause
          </button>

          <button
            type="button"
            disabled={isRunning || status === "created" || isBusy}
            onClick={onResume}
            title="Resume from SQLite checkpoint skipping scanned items (POST /scan/resume)"
            className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-mono text-[11px] font-semibold transition disabled:cursor-not-allowed disabled:opacity-40 ${
              status === "paused" || status === "failed"
                ? "border-emerald-500/50 bg-emerald-600 text-white hover:bg-emerald-500"
                : "border-zinc-700 bg-zinc-900 text-zinc-200 hover:border-zinc-500 hover:bg-zinc-800"
            }`}
          >
            {actionPending === "resume" ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <RotateCw className="h-3 w-3" />
            )}
            Resume
          </button>
        </div>
      </div>

      {/* Inline error bar for scan or control errors */}
      {(scanError || actionError) && (
        <div className="flex items-center gap-2 border-t border-red-500/30 bg-red-950/50 px-4 py-1.5 font-mono text-[11px] text-red-200">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-red-400" />
          <span className="truncate">{actionError || scanError}</span>
        </div>
      )}
    </div>
  );
}
