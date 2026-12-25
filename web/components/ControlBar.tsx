"use client";

import React, { useEffect, useState } from "react";
import { AlertTriangle, Play, Loader2, RotateCcw, CheckCircle2 } from "lucide-react";
import { HF_SPACE_ID, useW2nStore } from "@/store/useW2nStore";

export function ControlBar() {
  const whisperFile = useW2nStore((s) => s.whisperFile);
  const conversionStatus = useW2nStore((s) => s.conversionStatus);
  const isConverting = useW2nStore((s) => s.isConverting);
  const error = useW2nStore((s) => s.error);
  const convertAudio = useW2nStore((s) => s.convertAudio);

  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    if (!isConverting) {
      return;
    }
    const start = Date.now();
    const id = window.setInterval(() => {
      setElapsedSec((Date.now() - start) / 1000);
    }, 100);
    return () => window.clearInterval(id);
  }, [isConverting]);

  const canConvert = Boolean(whisperFile) && !isConverting;

  return (
    <section className="rounded-lg border border-zinc-200 bg-white p-5">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded border border-zinc-200 bg-zinc-50 px-2.5 py-1 font-mono text-[11px] text-zinc-700">
            ZeroGPU · {HF_SPACE_ID}
          </span>
          <span className="rounded border border-zinc-200 bg-zinc-50 px-2.5 py-1 font-mono text-[11px] text-zinc-600">
            16 kHz → 24 kHz
          </span>
          <span className="rounded border border-zinc-200 bg-zinc-50 px-2.5 py-1 font-mono text-[11px] text-zinc-600">
            200 Hz HPF · 32 steps
          </span>
          <span className="rounded border border-zinc-200 bg-zinc-50 px-2.5 py-1 font-mono text-[11px] text-zinc-600">
            max 15 s
          </span>
        </div>

        <div className="flex flex-col items-stretch sm:items-end">
          <button
            type="button"
            onClick={() => {
              setElapsedSec(0);
              void convertAudio();
            }}
            disabled={!canConvert}
            className="inline-flex items-center justify-center gap-2 rounded-md bg-blue-700 px-5 py-2.5 text-xs font-semibold tracking-wide text-white transition hover:bg-blue-800 disabled:cursor-not-allowed disabled:bg-zinc-200 disabled:text-zinc-500"
          >
            {conversionStatus === "uploading" ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Uploading...</span>
              </>
            ) : conversionStatus === "queued+converting" ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span className="font-mono">
                  Converting · {elapsedSec.toFixed(1)}s
                </span>
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5 fill-current" />
                <span>Convert Audio</span>
              </>
            )}
          </button>
        </div>
      </div>

      {conversionStatus === "queued+converting" && (
        <div className="mt-4 flex items-center gap-2 rounded-md border border-blue-200 bg-blue-50/50 px-3.5 py-2.5 text-xs text-blue-900">
          <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-blue-700" />
          <span>
            Model waking up, first run can take 1–2 min (ZeroGPU queue &amp;
            allocation).
          </span>
        </div>
      )}

      {conversionStatus === "done" && !error && (
        <div className="mt-4 flex items-center gap-2 rounded-md border border-emerald-200 bg-emerald-50/60 px-3.5 py-2 text-xs text-emerald-900">
          <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-700" />
          <span>Conversion complete — ready below.</span>
        </div>
      )}

      {conversionStatus === "error" && error && (
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-md border border-amber-200 bg-amber-50/70 px-3.5 py-2.5 text-xs text-amber-900">
          <div className="flex items-start gap-2">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
            <p className="font-medium">{error}</p>
          </div>
          <button
            type="button"
            onClick={() => {
              setElapsedSec(0);
              void convertAudio();
            }}
            className="inline-flex items-center gap-1.5 rounded border border-amber-300 bg-white px-3 py-1 text-xs font-medium text-amber-900 transition hover:bg-amber-100"
          >
            <RotateCcw className="h-3 w-3" />
            Retry
          </button>
        </div>
      )}
    </section>
  );
}
