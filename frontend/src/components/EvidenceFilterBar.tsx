"use client";

import { AlertTriangle, Copy, Filter, Layers, RotateCcw } from "lucide-react";
import type { ReviewStatus } from "@/lib/api";
import {
  formatStage1ClassLabel,
  formatStage2SubtypeLabel,
  getStage1ClassColors,
} from "@/components/StatusBadges";

export const DEFAULT_STAGE1_CLASSES: readonly string[] = [
  "handgun",
  "long_gun",
  "bladed_weapon",
];

export const DEFAULT_STAGE2_SUBTYPES: readonly string[] = [
  "revolver",
  "semi_auto_pistol",
  "rifle",
  "shotgun",
  "kitchen_knife",
  "folding_tactical_knife",
  "graphic_icon",
  "non_weapon_false_positive",
];

export interface EvidenceFilters {
  stage1Class: string;
  stage2Subtype: string;
  reviewStatus: "all" | ReviewStatus;
  minConf: number;
  extensionMismatchOnly: boolean;
  ignoreTinyIcons: boolean;
  collapseDuplicates: boolean;
  flaggedOnly: boolean;
}

export const DEFAULT_EVIDENCE_FILTERS: EvidenceFilters = {
  stage1Class: "all",
  stage2Subtype: "all",
  reviewStatus: "all",
  minConf: 0,
  extensionMismatchOnly: false,
  ignoreTinyIcons: false,
  collapseDuplicates: false,
  flaggedOnly: true,
};

interface EvidenceFilterBarProps {
  filters: EvidenceFilters;
  availableClasses?: string[];
  availableSubtypes?: string[];
  totalMatching: number;
  loading: boolean;
  onChange: (next: EvidenceFilters) => void;
  onReset: () => void;
}

export function EvidenceFilterBar({
  filters,
  availableClasses = [],
  availableSubtypes = [],
  totalMatching,
  loading,
  onChange,
  onReset,
}: EvidenceFilterBarProps) {
  const stage1ClassOptions = (() => {
    const normalized = new Map<string, string>();
    const seedClasses =
      availableClasses.length > 0 ? availableClasses : DEFAULT_STAGE1_CLASSES;
    for (const raw of seedClasses) {
      const trimmed = raw.trim();
      if (!trimmed) continue;
      const key = trimmed.toLowerCase();
      if (!normalized.has(key)) {
        normalized.set(key, trimmed);
      }
    }
    if (filters.stage1Class && filters.stage1Class !== "all") {
      const activeKey = filters.stage1Class.trim().toLowerCase();
      if (!normalized.has(activeKey)) {
        normalized.set(activeKey, filters.stage1Class.trim());
      }
    }
    return ["all", ...Array.from(normalized.values())];
  })();

  const subtypeOptions = (() => {
    const normalized = new Map<string, string>();
    const seedSubtypes =
      availableSubtypes.length > 0
        ? availableSubtypes
        : DEFAULT_STAGE2_SUBTYPES;
    for (const raw of seedSubtypes) {
      const trimmed = raw.trim();
      if (!trimmed) continue;
      const key = trimmed.toLowerCase();
      if (!normalized.has(key)) {
        normalized.set(key, trimmed);
      }
    }
    if (filters.stage2Subtype && filters.stage2Subtype !== "all") {
      const activeKey = filters.stage2Subtype.trim().toLowerCase();
      if (!normalized.has(activeKey)) {
        normalized.set(activeKey, filters.stage2Subtype.trim());
      }
    }
    return Array.from(normalized.values());
  })();

  const isDirty =
    filters.stage1Class !== DEFAULT_EVIDENCE_FILTERS.stage1Class ||
    filters.stage2Subtype !== DEFAULT_EVIDENCE_FILTERS.stage2Subtype ||
    filters.reviewStatus !== DEFAULT_EVIDENCE_FILTERS.reviewStatus ||
    filters.minConf !== DEFAULT_EVIDENCE_FILTERS.minConf ||
    filters.extensionMismatchOnly !==
      DEFAULT_EVIDENCE_FILTERS.extensionMismatchOnly ||
    filters.ignoreTinyIcons !== DEFAULT_EVIDENCE_FILTERS.ignoreTinyIcons ||
    filters.collapseDuplicates !== DEFAULT_EVIDENCE_FILTERS.collapseDuplicates ||
    filters.flaggedOnly !== DEFAULT_EVIDENCE_FILTERS.flaggedOnly;

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800/90 bg-[#0b0e15] px-4 py-2">
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
          <Filter className="h-3.5 w-3.5 text-zinc-400" />
          <span>Filters</span>
        </div>

        {/* Stage 1 Class */}
        <div className="flex items-center gap-1 rounded border border-zinc-800 bg-zinc-950 p-0.5">
          <span className="px-1.5 font-mono text-[10px] uppercase text-zinc-500">
            Class
          </span>
          {stage1ClassOptions.map((cls) => {
            const active =
              filters.stage1Class.toLowerCase() === cls.toLowerCase();
            const activeStyle =
              cls === "all"
                ? "bg-zinc-800 text-zinc-100 border-zinc-600"
                : getStage1ClassColors(cls).filterActive;
            return (
              <button
                key={cls}
                type="button"
                onClick={() => onChange({ ...filters, stage1Class: cls })}
                className={`rounded border px-2 py-0.5 font-mono text-[11px] font-semibold capitalize transition ${
                  active
                    ? activeStyle
                    : "border-transparent text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
                }`}
              >
                {cls === "all" ? "All" : formatStage1ClassLabel(cls)}
              </button>
            );
          })}
        </div>

        {/* Stage 2 Sub-Type Dropdown */}
        <div className="flex items-center gap-1.5 rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5">
          <label
            htmlFor="stage2-subtype-filter"
            className="font-mono text-[10px] uppercase text-zinc-500"
          >
            Sub-Type
          </label>
          <select
            id="stage2-subtype-filter"
            value={filters.stage2Subtype}
            onChange={(e) =>
              onChange({ ...filters, stage2Subtype: e.target.value })
            }
            className="bg-zinc-950 py-0.5 font-mono text-[11px] text-zinc-200 focus:outline-none"
          >
            <option value="all">All</option>
            {subtypeOptions.map((sub) => (
              <option key={sub} value={sub}>
                {formatStage2SubtypeLabel(sub)}
              </option>
            ))}
          </select>
        </div>

        {/* Review Status */}
        <div className="flex items-center gap-1 rounded border border-zinc-800 bg-zinc-950 p-0.5">
          <span className="px-1.5 font-mono text-[10px] uppercase text-zinc-500">
            Verdict
          </span>
          {(
            [
              { value: "all", label: "All" },
              { value: "pending", label: "pending" },
              { value: "confirmed", label: "confirmed" },
              { value: "false_alarm", label: "false_alarm" },
            ] as const
          ).map((opt) => {
            const active = filters.reviewStatus === opt.value;
            const activeStyle =
              opt.value === "confirmed"
                ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/45"
                : opt.value === "false_alarm"
                  ? "bg-orange-500/20 text-orange-300 border-orange-500/45"
                  : opt.value === "pending"
                    ? "bg-amber-500/15 text-amber-200 border-amber-500/40"
                    : "bg-zinc-800 text-zinc-100 border-zinc-600";
            return (
              <button
                key={opt.value}
                type="button"
                onClick={() =>
                  onChange({ ...filters, reviewStatus: opt.value })
                }
                className={`rounded border px-2 py-0.5 font-mono text-[11px] font-medium transition ${
                  active
                    ? activeStyle
                    : "border-transparent text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>

        {/* Minimum Confidence Slider */}
        <div className="flex items-center gap-2 rounded border border-zinc-800 bg-zinc-950 px-2.5 py-1">
          <label
            htmlFor="min-conf-filter"
            className="font-mono text-[10px] uppercase text-zinc-500"
          >
            Min Conf
          </label>
          <input
            id="min-conf-filter"
            type="range"
            min={0}
            max={0.95}
            step={0.05}
            value={filters.minConf}
            onChange={(e) =>
              onChange({ ...filters, minConf: parseFloat(e.target.value) })
            }
            className="h-1 w-24 cursor-pointer rounded bg-zinc-800"
          />
          <span className="w-11 text-right font-mono text-[11px] font-semibold text-sky-300 tabular-nums">
            {filters.minConf === 0 ? "Any" : `≥${filters.minConf.toFixed(2)}`}
          </span>
        </div>

        {/* Disguised Files Only Toggle */}
        <button
          type="button"
          role="switch"
          aria-checked={filters.extensionMismatchOnly}
          onClick={() =>
            onChange({
              ...filters,
              extensionMismatchOnly: !filters.extensionMismatchOnly,
            })
          }
          className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-mono text-[11px] font-semibold transition ${
            filters.extensionMismatchOnly
              ? "border-red-400/80 bg-red-600/25 text-red-200 shadow-xs shadow-red-950/60"
              : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
          }`}
        >
          <AlertTriangle
            className={`h-3.5 w-3.5 ${
              filters.extensionMismatchOnly ? "text-red-400" : "text-zinc-500"
            }`}
          />
          <span>Disguised Files Only</span>
          <span
            className={`ml-0.5 inline-flex h-3.5 w-6 items-center rounded-full p-0.5 transition ${
              filters.extensionMismatchOnly ? "bg-red-500" : "bg-zinc-700"
            }`}
          >
            <span
              className={`h-2.5 w-2.5 rounded-full bg-white transition-transform ${
                filters.extensionMismatchOnly ? "translate-x-2.5" : ""
              }`}
            />
          </span>
        </button>

        {/* Ignore Tiny Icons (< 128px) Toggle */}
        <button
          type="button"
          role="switch"
          aria-checked={filters.ignoreTinyIcons}
          onClick={() =>
            onChange({
              ...filters,
              ignoreTinyIcons: !filters.ignoreTinyIcons,
            })
          }
          title="Hide artifacts smaller than 128px on either side (e.g. slide icons)"
          className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-mono text-[11px] transition ${
            filters.ignoreTinyIcons
              ? "border-indigo-500/50 bg-indigo-500/15 text-indigo-200"
              : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
          }`}
        >
          <Layers
            className={`h-3.5 w-3.5 ${
              filters.ignoreTinyIcons ? "text-indigo-300" : "text-zinc-500"
            }`}
          />
          <span>Ignore tiny icons (&lt; 128px)</span>
        </button>

        {/* Collapse Duplicates (dHash Burst Clustering) Toggle */}
        <button
          type="button"
          role="switch"
          aria-checked={filters.collapseDuplicates}
          onClick={() =>
            onChange({
              ...filters,
              collapseDuplicates: !filters.collapseDuplicates,
            })
          }
          title="Collapse perceptually similar burst frames / near-duplicates into one representative per cluster"
          className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-mono text-[11px] font-semibold transition ${
            filters.collapseDuplicates
              ? "border-cyan-500/60 bg-cyan-500/20 text-cyan-200"
              : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
          }`}
        >
          <Copy
            className={`h-3.5 w-3.5 ${
              filters.collapseDuplicates ? "text-cyan-300" : "text-zinc-500"
            }`}
          />
          <span>Collapse Duplicates</span>
        </button>

        {/* Flagged Only Toggle */}
        <button
          type="button"
          role="switch"
          aria-checked={filters.flaggedOnly}
          onClick={() =>
            onChange({
              ...filters,
              flaggedOnly: !filters.flaggedOnly,
            })
          }
          title="Show only evidence items with weapon detections (disable to inspect clean items too)"
          className={`inline-flex items-center gap-1.5 rounded border px-2 py-1 font-mono text-[11px] transition ${
            filters.flaggedOnly
              ? "border-sky-500/40 bg-sky-500/10 text-sky-300"
              : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
          }`}
        >
          <span>Flagged Only</span>
        </button>
      </div>

      {/* Right: Matching Count & Reset */}
      <div className="flex items-center gap-2">
        <span className="font-mono text-[11px] text-zinc-400 tabular-nums">
          {loading ? (
            "Querying…"
          ) : (
            <>
              <strong className="text-zinc-100">
                {totalMatching.toLocaleString()}
              </strong>{" "}
              match{totalMatching === 1 ? "" : "es"}
            </>
          )}
        </span>

        {isDirty && (
          <button
            type="button"
            onClick={onReset}
            className="inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-900 px-2 py-1 font-mono text-[10px] font-medium text-zinc-300 transition hover:border-zinc-500 hover:bg-zinc-800 hover:text-zinc-100"
          >
            <RotateCcw className="h-3 w-3" />
            Reset
          </button>
        )}
      </div>
    </div>
  );
}
