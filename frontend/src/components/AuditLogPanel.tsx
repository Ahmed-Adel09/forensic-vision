"use client";

import { useMemo, useState } from "react";
import {
  ArrowDownUp,
  ChevronDown,
  ChevronRight,
  Clock,
  Loader2,
  RefreshCw,
  ScrollText,
  ShieldCheck,
} from "lucide-react";
import type { AuditLogEntry } from "@/lib/api";
import {
  formatTimestamp,
  parseJsonSafe,
  summarizeAuditEvent,
} from "@/lib/format";
import { CopyButton } from "./CopyButton";
import { AuditEventBadge } from "./StatusBadges";

interface AuditLogPanelProps {
  logs: AuditLogEntry[];
  loading: boolean;
  onRefresh: () => void;
}

export function AuditLogPanel({
  logs,
  loading,
  onRefresh,
}: AuditLogPanelProps) {
  const [eventFilter, setEventFilter] = useState<string>("all");
  const [reverseOrder, setReverseOrder] = useState(false);
  const [expandedIds, setExpandedIds] = useState<Set<number>>(new Set());

  const eventTypes = useMemo(() => {
    const types = new Set<string>();
    for (const log of logs) {
      types.add(log.event_type);
    }
    return Array.from(types).sort();
  }, [logs]);

  const visibleLogs = useMemo(() => {
    const filtered =
      eventFilter === "all"
        ? logs
        : logs.filter((l) => l.event_type === eventFilter);
    return reverseOrder ? [...filtered].reverse() : filtered;
  }, [logs, eventFilter, reverseOrder]);

  const toggleExpand = (id: number) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  };

  return (
    <section className="flex min-h-0 flex-1 flex-col bg-[#090b0f]">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800/90 bg-[#0b0e15] px-5 py-2.5">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <ScrollText className="h-4 w-4 text-sky-400" />
            <h2 className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-200">
              Chain-of-Custody Audit Log
            </h2>
            <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400 tabular-nums">
              {visibleLogs.length} / {logs.length}
            </span>
          </div>

          <span className="hidden items-center gap-1 rounded border border-emerald-500/25 bg-emerald-500/5 px-2 py-0.5 font-mono text-[10px] text-emerald-300/90 md:inline-flex">
            <ShieldCheck className="h-3 w-3" />
            Append-Only SQLite WAL Record
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Filter audit events by type"
            value={eventFilter}
            onChange={(e) => setEventFilter(e.target.value)}
            className="rounded border border-zinc-800 bg-zinc-950 px-2 py-1 font-mono text-[11px] text-zinc-200 focus:border-sky-500 focus:outline-none"
          >
            <option value="all">All event types ({logs.length})</option>
            {eventTypes.map((et) => (
              <option key={et} value={et}>
                {et}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => setReverseOrder((prev) => !prev)}
            className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-950 px-2.5 py-1 font-mono text-[11px] text-zinc-300 transition hover:border-zinc-600 hover:bg-zinc-900"
          >
            <ArrowDownUp className="h-3 w-3" />
            {reverseOrder ? "Newest First" : "Chronological"}
          </button>

          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 font-mono text-[11px] text-zinc-200 transition hover:border-zinc-500 hover:bg-zinc-800 disabled:opacity-50"
          >
            <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {/* Audit Log Entries */}
      <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
        {loading && logs.length === 0 ? (
          <div className="flex items-center justify-center gap-2 py-20 font-mono text-xs text-zinc-400">
            <Loader2 className="h-4 w-4 animate-spin text-sky-400" />
            Loading chain-of-custody events…
          </div>
        ) : visibleLogs.length === 0 ? (
          <div className="rounded-md border border-dashed border-zinc-800 py-16 text-center text-xs text-zinc-500">
            No audit log entries recorded for this filter.
          </div>
        ) : (
          <div className="mx-auto max-w-5xl space-y-2">
            {visibleLogs.map((entry) => {
              const parsed = parseJsonSafe(entry.details_json);
              const summary = summarizeAuditEvent(entry.event_type, parsed);
              const expanded = expandedIds.has(entry.id);
              const prettyJson = parsed
                ? JSON.stringify(parsed, null, 2)
                : entry.details_json;

              return (
                <article
                  key={entry.id}
                  className="overflow-hidden rounded-md border border-zinc-800/90 bg-[#0e121a]"
                >
                  <div
                    onClick={() => toggleExpand(entry.id)}
                    className="flex cursor-pointer flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 transition hover:bg-zinc-800/40"
                  >
                    <div className="flex min-w-0 flex-1 items-center gap-2.5">
                      <span className="text-zinc-500">
                        {expanded ? (
                          <ChevronDown className="h-3.5 w-3.5" />
                        ) : (
                          <ChevronRight className="h-3.5 w-3.5" />
                        )}
                      </span>
                      <span className="font-mono text-[11px] font-semibold text-zinc-500 tabular-nums">
                        #{entry.id}
                      </span>
                      <AuditEventBadge eventType={entry.event_type} />
                      <span className="truncate text-xs text-zinc-200">
                        {summary}
                      </span>
                    </div>

                    <div className="flex items-center gap-1.5 font-mono text-[11px] text-zinc-400 tabular-nums">
                      <Clock className="h-3 w-3 text-zinc-500" />
                      <span>{formatTimestamp(entry.created_at)}</span>
                    </div>
                  </div>

                  {expanded && (
                    <div className="border-t border-zinc-800/80 bg-[#090c12] px-4 py-3">
                      <div className="mb-1.5 flex items-center justify-between">
                        <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                          Event Payload (JSON)
                        </span>
                        <CopyButton value={prettyJson} label="Copy JSON" />
                      </div>
                      <pre className="overflow-x-auto rounded border border-zinc-800/90 bg-zinc-950 p-3 font-mono text-[11px] leading-relaxed text-zinc-300">
                        {prettyJson}
                      </pre>
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
