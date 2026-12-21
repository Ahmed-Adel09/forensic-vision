"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertCircle,
  Cpu,
  FolderOpen,
  Loader2,
  Play,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import {
  ApiError,
  createCase,
  pickFolder,
  startScan,
  type ExecutionProvider,
} from "@/lib/api";

const DEMO_FIXTURE_PATH = "backend/tests/fixtures/demo_images";

const PROVIDERS: { value: ExecutionProvider; label: string; hint: string }[] = [
  {
    value: "CPUExecutionProvider",
    label: "CPUExecutionProvider",
    hint: "Universal deterministic offline CPU inference",
  },
  {
    value: "CUDAExecutionProvider",
    label: "CUDAExecutionProvider",
    hint: "NVIDIA GPU acceleration (falls back to CPU if unavailable)",
  },
  {
    value: "OpenVINOExecutionProvider",
    label: "OpenVINOExecutionProvider",
    hint: "Intel CPU/iGPU/NPU acceleration (falls back to CPU if unavailable)",
  },
];

interface NewCaseModalProps {
  open: boolean;
  onClose: () => void;
  onCreated?: () => void;
}

export function NewCaseModal({ open, onClose, onCreated }: NewCaseModalProps) {
  const router = useRouter();

  const [name, setName] = useState("");
  const [investigator, setInvestigator] = useState("");
  const [targetPath, setTargetPath] = useState("");
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.35);
  const [provider, setProvider] = useState<ExecutionProvider>(
    "CPUExecutionProvider"
  );
  const [ignoreTinyIcons, setIgnoreTinyIcons] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [pickingFolder, setPickingFolder] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !submitting && !pickingFolder) {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, submitting, pickingFolder, onClose]);

  if (!open) return null;

  const handleBrowseFolder = async () => {
    setPickingFolder(true);
    setError(null);
    try {
      const result = await pickFolder();
      if (result.path) {
        setTargetPath(result.path);
      }
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.detail);
      } else if (err instanceof Error) {
        setError(err.message);
      } else {
        setError("Unable to open native folder picker.");
      }
    } finally {
      setPickingFolder(false);
    }
  };

  const handleQuickFillDemo = () => {
    setTargetPath(DEMO_FIXTURE_PATH);
    if (!name.trim()) {
      setName("Demo Fixture Verification — Stage 1");
    }
    if (!investigator.trim()) {
      setInvestigator("Forensic Analyst");
    }
    setError(null);
  };

  const handleSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setError(null);

    if (!name.trim() || !investigator.trim() || !targetPath.trim()) {
      setError(
        "Case Name, Investigator Name, and Local Target Folder Path are required."
      );
      return;
    }

    setSubmitting(true);
    try {
      const created = await createCase({
        name: name.trim(),
        investigator: investigator.trim(),
        target_path: targetPath.trim(),
        provider,
        confidence_threshold: Number(confidenceThreshold.toFixed(2)),
        min_scan_dimension: ignoreTinyIcons ? 128 : 0,
      });

      try {
        await startScan(created.id);
      } catch {
        // Case was persisted; user can manually trigger Start inside the workspace
      }

      onCreated?.();
      onClose();
      router.push(`/cases/${created.id}`);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.detail);
      } else if (err instanceof Error) {
        setError(err.message);
      } else {
        setError("Unexpected error creating forensic case.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs"
      onClick={() => {
        if (!submitting) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="new-case-modal-title"
        className="w-full max-w-xl rounded-lg border border-zinc-700/80 bg-[#11151d] shadow-2xl shadow-black/80"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3.5">
          <div>
            <h2
              id="new-case-modal-title"
              className="text-sm font-semibold tracking-wide text-zinc-100 uppercase"
            >
              Initialize New Forensic Triage Case
            </h2>
            <p className="mt-0.5 text-xs text-zinc-400">
              Hashes Stage 1 ONNX model and begins strictly read-only evidence scan.
            </p>
          </div>
          <button
            type="button"
            disabled={submitting}
            onClick={onClose}
            className="rounded p-1 text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100 disabled:opacity-50"
            aria-label="Close modal"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 p-5">
          {error && (
            <div className="flex items-start gap-2.5 rounded-md border border-red-500/45 bg-red-950/50 px-3.5 py-2.5 text-xs text-red-200">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
              <div className="font-mono leading-relaxed break-words">{error}</div>
            </div>
          )}

          {/* Case Name & Investigator */}
          <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
            <div>
              <label
                htmlFor="case-name"
                className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-zinc-400"
              >
                Case Name
              </label>
              <input
                id="case-name"
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. Operation Nightwatch — Drive #01"
                className="w-full rounded border border-zinc-700/80 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-600 focus:border-sky-500 focus:outline-none"
              />
            </div>

            <div>
              <label
                htmlFor="case-investigator"
                className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-zinc-400"
              >
                Investigator Name
              </label>
              <input
                id="case-investigator"
                type="text"
                required
                value={investigator}
                onChange={(e) => setInvestigator(e.target.value)}
                placeholder="e.g. Det. A. Vance"
                className="w-full rounded border border-zinc-700/80 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-600 focus:border-sky-500 focus:outline-none"
              />
            </div>
          </div>

          {/* Local Target Folder Path */}
          <div>
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <label
                htmlFor="target-path"
                className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400"
              >
                <FolderOpen className="h-3.5 w-3.5 text-sky-400" />
                Local Target Folder Path
              </label>
              <button
                type="button"
                onClick={handleQuickFillDemo}
                className="inline-flex items-center gap-1 rounded border border-sky-500/40 bg-sky-500/10 px-2 py-0.5 font-mono text-[10px] font-medium text-sky-300 transition hover:border-sky-400 hover:bg-sky-500/20"
              >
                <Sparkles className="h-3 w-3" />
                Quick-Fill Demo Fixtures
              </button>
            </div>
            <div className="flex items-center gap-2">
              <input
                id="target-path"
                type="text"
                required
                value={targetPath}
                onChange={(e) => setTargetPath(e.target.value)}
                placeholder="C:\Evidence\Seized_USB_01 or backend/tests/fixtures/demo_images"
                className="min-w-0 flex-1 rounded border border-zinc-700/80 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 placeholder-zinc-600 focus:border-sky-500 focus:outline-none"
              />
              <button
                type="button"
                disabled={pickingFolder || submitting}
                onClick={() => void handleBrowseFolder()}
                title="Open native OS folder picker"
                className="inline-flex shrink-0 items-center gap-1.5 rounded border border-zinc-700 bg-zinc-900 px-3 py-2 font-mono text-xs font-medium text-zinc-200 transition hover:border-sky-500/60 hover:bg-zinc-800 hover:text-sky-200 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {pickingFolder ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-400" />
                    <span>Picking…</span>
                  </>
                ) : (
                  <>
                    <FolderOpen className="h-3.5 w-3.5 text-sky-400" />
                    <span>Browse…</span>
                  </>
                )}
              </button>
            </div>
            <p className="mt-1 font-mono text-[10px] text-zinc-500">
              Fixture path:{" "}
              <span className="text-zinc-400">{DEMO_FIXTURE_PATH}</span>
            </p>
          </div>

          {/* Confidence Threshold */}
          <div className="rounded-md border border-zinc-800 bg-zinc-950/70 p-3.5">
            <div className="mb-2 flex items-center justify-between">
              <label
                htmlFor="confidence-slider"
                className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400"
              >
                Stage 1 Confidence Threshold
              </label>
              <span className="rounded border border-sky-500/35 bg-sky-500/10 px-2 py-0.5 font-mono text-xs font-semibold text-sky-300 tabular-nums">
                {confidenceThreshold.toFixed(2)} (
                {Math.round(confidenceThreshold * 100)}%)
              </span>
            </div>
            <input
              id="confidence-slider"
              type="range"
              min={0.1}
              max={0.95}
              step={0.01}
              value={confidenceThreshold}
              onChange={(e) => setConfidenceThreshold(parseFloat(e.target.value))}
              className="h-1.5 w-full cursor-pointer rounded-lg bg-zinc-800"
            />
            <div className="mt-1.5 flex justify-between font-mono text-[10px] text-zinc-500">
              <span>0.10 High Recall</span>
              <span>0.35 Default</span>
              <span>0.95 High Precision</span>
            </div>
          </div>

          {/* Execution Provider */}
          <div>
            <label
              htmlFor="execution-provider"
              className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400"
            >
              <Cpu className="h-3.5 w-3.5 text-zinc-400" />
              ONNX Runtime Execution Provider
            </label>
            <select
              id="execution-provider"
              value={provider}
              onChange={(e) => setProvider(e.target.value as ExecutionProvider)}
              className="w-full rounded border border-zinc-700/80 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-sky-500 focus:outline-none"
            >
              {PROVIDERS.map((p) => (
                <option key={p.value} value={p.value}>
                  {p.label}
                </option>
              ))}
            </select>
            <p className="mt-1 text-[11px] text-zinc-500">
              {PROVIDERS.find((p) => p.value === provider)?.hint}
            </p>
          </div>

          {/* Optional Tiny-Icon Suppression */}
          <label className="flex cursor-pointer items-start gap-2.5 rounded-md border border-zinc-800 bg-zinc-950/70 px-3.5 py-2.5 text-xs transition hover:border-zinc-700">
            <input
              type="checkbox"
              checked={ignoreTinyIcons}
              onChange={(e) => setIgnoreTinyIcons(e.target.checked)}
              className="mt-0.5 h-3.5 w-3.5 rounded border-zinc-700 bg-zinc-900 accent-sky-500"
            />
            <div>
              <span className="font-mono text-[11px] font-semibold text-zinc-200">
                Ignore tiny icons (&lt; 128px)
              </span>
              <p className="mt-0.5 text-[11px] text-zinc-500">
                Skip inference on graphics smaller than 128×128 px (such as small
                slide icons). Leave unchecked to scan all image sizes.
              </p>
            </div>
          </label>

          {/* Chain-of-custody assurance */}
          <div className="flex items-center gap-2 rounded border border-emerald-500/25 bg-emerald-500/5 px-3 py-2 text-[11px] text-emerald-300/90">
            <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-400" />
            <span>
              Strictly read-only ingestion: magic-byte detection, in-memory ZIP
              inspection, zero writes to source evidence media.
            </span>
          </div>

          {/* Actions */}
          <div className="flex items-center justify-end gap-2.5 border-t border-zinc-800 pt-3.5">
            <button
              type="button"
              disabled={submitting}
              onClick={onClose}
              className="rounded border border-zinc-700 bg-zinc-900 px-3.5 py-2 text-xs font-medium text-zinc-300 transition hover:bg-zinc-800 hover:text-zinc-100 disabled:opacity-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 rounded border border-sky-400/50 bg-sky-600 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {submitting ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Initializing &amp; Starting Scan…
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5 fill-current" />
                  Create Case &amp; Start Scan
                </>
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
