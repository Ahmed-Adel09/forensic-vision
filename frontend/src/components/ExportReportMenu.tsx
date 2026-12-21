"use client";

import { useEffect, useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  Download,
  FileCode,
  FileJson,
  FileSpreadsheet,
  Loader2,
} from "lucide-react";
import {
  ApiError,
  downloadCaseReport,
  type ReportFormat,
} from "@/lib/api";

interface ExportReportMenuProps {
  caseId: number;
  onExported?: (format: ReportFormat, filename: string) => void;
  onError?: (message: string) => void;
}

const REPORT_OPTIONS: {
  format: ReportFormat;
  label: string;
  description: string;
  icon: React.ReactNode;
}[] = [
  {
    format: "html",
    label: "HTML Forensic Report",
    description: "Self-contained report with embedded annotated thumbnails",
    icon: <FileCode className="h-4 w-4 text-sky-400" />,
  },
  {
    format: "csv",
    label: "CSV Spreadsheet",
    description: "Tabular evidence inventory, hashes, bboxes & verdicts",
    icon: <FileSpreadsheet className="h-4 w-4 text-emerald-400" />,
  },
  {
    format: "json",
    label: "JSON Bundle",
    description: "Structured case metadata, detections, EXIF & audit trail",
    icon: <FileJson className="h-4 w-4 text-amber-400" />,
  },
];

export function ExportReportMenu({
  caseId,
  onExported,
  onError,
}: ExportReportMenuProps) {
  const [open, setOpen] = useState(false);
  const [downloading, setDownloading] = useState<ReportFormat | null>(null);
  const [lastSuccess, setLastSuccess] = useState<ReportFormat | null>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const handleClickOutside = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const handleEscape = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
      }
    };
    window.addEventListener("mousedown", handleClickOutside);
    window.addEventListener("keydown", handleEscape);
    return () => {
      window.removeEventListener("mousedown", handleClickOutside);
      window.removeEventListener("keydown", handleEscape);
    };
  }, [open]);

  const handleDownload = async (format: ReportFormat) => {
    setDownloading(format);
    try {
      const filename = await downloadCaseReport(caseId, format);
      setLastSuccess(format);
      onExported?.(format, filename);
      window.setTimeout(() => setLastSuccess(null), 2200);
      setOpen(false);
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Report export failed.";
      onError?.(msg);
    } finally {
      setDownloading(null);
    }
  };

  return (
    <div ref={menuRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        disabled={downloading !== null}
        aria-haspopup="menu"
        aria-expanded={open}
        className="inline-flex items-center gap-1.5 rounded border border-sky-500/45 bg-sky-600/20 px-3 py-1.5 font-mono text-[11px] font-semibold text-sky-200 transition hover:border-sky-400 hover:bg-sky-600/30 disabled:opacity-60"
      >
        {downloading ? (
          <Loader2 className="h-3.5 w-3.5 animate-spin" />
        ) : lastSuccess ? (
          <Check className="h-3.5 w-3.5 text-emerald-400" />
        ) : (
          <Download className="h-3.5 w-3.5" />
        )}
        <span>
          {downloading
            ? `Exporting ${downloading.toUpperCase()}…`
            : "Export Report"}
        </span>
        <ChevronDown
          className={`h-3 w-3 transition-transform ${open ? "rotate-180" : ""}`}
        />
      </button>

      {open && (
        <div
          role="menu"
          className="absolute right-0 z-40 mt-1.5 w-72 overflow-hidden rounded-md border border-zinc-700/90 bg-[#111620] shadow-2xl shadow-black/80"
        >
          <div className="border-b border-zinc-800 px-3 py-2 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
            Forensic Report Exports
          </div>
          <div className="divide-y divide-zinc-800/70">
            {REPORT_OPTIONS.map((opt) => {
              const isFetching = downloading === opt.format;
              return (
                <button
                  key={opt.format}
                  type="button"
                  role="menuitem"
                  disabled={downloading !== null}
                  onClick={() => void handleDownload(opt.format)}
                  className="flex w-full items-start gap-2.5 px-3 py-2.5 text-left transition hover:bg-zinc-800/70 disabled:opacity-50"
                >
                  <div className="mt-0.5 shrink-0">
                    {isFetching ? (
                      <Loader2 className="h-4 w-4 animate-spin text-sky-400" />
                    ) : (
                      opt.icon
                    )}
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-zinc-100">
                        {opt.label}
                      </span>
                      <span className="rounded bg-zinc-900 px-1.5 py-0.5 font-mono text-[9px] uppercase text-zinc-400">
                        .{opt.format}
                      </span>
                    </div>
                    <p className="mt-0.5 text-[11px] leading-snug text-zinc-400">
                      {opt.description}
                    </p>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
