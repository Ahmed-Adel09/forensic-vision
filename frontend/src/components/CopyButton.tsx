"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";

interface CopyButtonProps {
  value: string;
  label?: string;
  title?: string;
  className?: string;
}

export function CopyButton({
  value,
  label,
  title = "Copy to clipboard",
  className = "",
}: CopyButtonProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async (e: React.MouseEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    e.preventDefault();
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(value);
      } else {
        const textarea = document.createElement("textarea");
        textarea.value = value;
        textarea.style.position = "fixed";
        textarea.style.opacity = "0";
        document.body.appendChild(textarea);
        textarea.select();
        document.execCommand("copy");
        textarea.remove();
      }
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard blocked
    }
  };

  return (
    <button
      type="button"
      onClick={handleCopy}
      title={copied ? "Copied!" : title}
      className={`inline-flex items-center gap-1 rounded border border-zinc-700/80 bg-zinc-800/80 px-1.5 py-0.5 font-mono text-[11px] text-zinc-300 transition hover:border-zinc-500 hover:bg-zinc-700 hover:text-zinc-100 ${className}`}
    >
      {copied ? (
        <>
          <Check className="h-3 w-3 text-emerald-400" />
          <span className="text-emerald-300">{label ? "Copied" : ""}</span>
        </>
      ) : (
        <>
          <Copy className="h-3 w-3" />
          {label ? <span>{label}</span> : null}
        </>
      )}
    </button>
  );
}
