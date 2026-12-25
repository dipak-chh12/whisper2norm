"use client";

import React from "react";
import { Download, Trash2, Clock, Sparkles } from "lucide-react";
import { useW2nStore, type ConversionEntry } from "@/store/useW2nStore";
import { WaveformPlayer } from "@/components/WaveformPlayer";
import { GradCamPanel } from "@/components/GradCamPanel";

function triggerDownload(entry: ConversionEntry) {
  const stem = entry.whisperName.replace(/\.[^/.]+$/, "");
  const a = document.createElement("a");
  a.href = entry.outputUrl;
  a.download = `whisper2normal-${stem}-seed${entry.params.seed}.wav`;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

export function ResultComparison() {
  const currentResult = useW2nStore((s) => s.currentResult);
  const history = useW2nStore((s) => s.history);
  const selectHistoryEntry = useW2nStore((s) => s.selectHistoryEntry);
  const removeHistoryEntry = useW2nStore((s) => s.removeHistoryEntry);
  const clearHistory = useW2nStore((s) => s.clearHistory);

  if (!currentResult) {
    return (
      <section className="rounded-lg border border-dashed border-zinc-200 bg-white/70 px-6 py-8 text-center">
        <p className="text-xs font-medium text-zinc-600">
          Upload or record a whisper clip, then click{" "}
          <span className="font-semibold text-zinc-900">Convert Audio</span> to
          compare the 16 kHz soundwave, 24 kHz voiced waveform, and whisper2normal
          Grad-CAM.
        </p>
      </section>
    );
  }

  return (
    <div className="space-y-4">
      {/* Active Comparison Card */}
      <section className="rounded-lg border border-zinc-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-100 pb-4">
          <div>
            <div className="flex items-center gap-2">
              <Sparkles className="h-3.5 w-3.5 text-blue-700" />
              <h3 className="text-sm font-semibold tracking-tight text-zinc-900">
                Conversion Output &amp; Soundwaves
              </h3>
            </div>
            <p className="mt-0.5 text-xs text-zinc-500">
              {currentResult.whisperName}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded border border-zinc-200 bg-zinc-50 px-2.5 py-1 font-mono text-[11px] text-zinc-700">
              {currentResult.inferenceMs.toLocaleString()} ms
            </span>
            <span className="rounded border border-zinc-200 bg-zinc-50 px-2.5 py-1 font-mono text-[11px] text-zinc-700">
              {currentResult.durationSec.toFixed(2)} s
            </span>
            <span className="rounded border border-zinc-200 bg-zinc-50 px-2.5 py-1 font-mono text-[11px] text-zinc-700">
              16 kHz → 24 kHz
            </span>
            <button
              type="button"
              onClick={() => triggerDownload(currentResult)}
              className="inline-flex items-center gap-1.5 rounded-md border border-zinc-900 bg-zinc-900 px-3 py-1 text-xs font-medium text-white transition hover:bg-zinc-800"
            >
              <Download className="h-3.5 w-3.5" />
              Download .wav
            </button>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="rounded-md border border-zinc-200 bg-zinc-50/60 p-4">
            <div className="mb-2.5 flex items-center justify-between">
              <span className="text-xs font-semibold text-zinc-800">
                Whisper Input (16 kHz src)
              </span>
              {currentResult.whisperDurationSec !== null && (
                <span className="font-mono text-[11px] text-zinc-500">
                  {currentResult.whisperDurationSec.toFixed(2)} s
                </span>
              )}
            </div>
            <WaveformPlayer
              key={`in-${currentResult.id}`}
              src={currentResult.whisperUrl}
              accent="zinc"
            />
          </div>

          <div className="rounded-md border border-blue-200 bg-blue-50/30 p-4">
            <div className="mb-2.5 flex items-center justify-between">
              <span className="text-xs font-semibold text-zinc-900">
                Voiced Output (24 kHz)
              </span>
              <span className="font-mono text-[11px] text-blue-700">
                {currentResult.durationSec.toFixed(2)} s
              </span>
            </div>
            <WaveformPlayer
              key={`out-${currentResult.id}`}
              src={currentResult.outputUrl}
              accent="blue"
            />
          </div>
        </div>
      </section>

      {/* Grad-CAM & Mel-Spectrogram */}
      {currentResult.gradcam && (
        <GradCamPanel
          gradcam={currentResult.gradcam}
          durationSec={currentResult.durationSec}
        />
      )}

      {/* Session History */}
      {history.length > 0 && (
        <section className="rounded-lg border border-zinc-200 bg-white p-5">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Clock className="h-3.5 w-3.5 text-zinc-400" />
              <h4 className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
                Session History ({history.length})
              </h4>
            </div>
            {history.length > 1 && (
              <button
                type="button"
                onClick={clearHistory}
                className="text-xs font-medium text-zinc-500 transition hover:text-red-700"
              >
                Clear All
              </button>
            )}
          </div>

          <div className="divide-y divide-zinc-100 rounded-md border border-zinc-200">
            {history.map((item) => {
              const isActive = item.id === currentResult.id;
              return (
                <div
                  key={item.id}
                  className={`flex flex-wrap items-center justify-between gap-3 px-3.5 py-2.5 transition ${
                    isActive ? "bg-blue-50/40" : "hover:bg-zinc-50"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => selectHistoryEntry(item.id)}
                    className="flex min-w-0 flex-1 flex-col items-start text-left"
                  >
                    <div className="flex w-full items-center gap-2">
                      <span className="truncate text-xs font-medium text-zinc-900">
                        {item.whisperName}
                      </span>
                      <span className="shrink-0 font-mono text-[11px] text-zinc-400">
                        {item.createdAt}
                      </span>
                    </div>
                    <div className="mt-1 flex flex-wrap gap-1.5 font-mono text-[10px] text-zinc-500">
                      <span className="rounded bg-zinc-100 px-1.5 py-0.5">
                        W_WH {item.params.wWh.toFixed(1)}
                      </span>
                      <span className="rounded bg-zinc-100 px-1.5 py-0.5">
                        steps {item.params.steps}
                      </span>
                      <span className="rounded bg-zinc-100 px-1.5 py-0.5">
                        HPF {item.params.applyHpf ? "on" : "off"}
                      </span>
                      <span className="rounded bg-zinc-100 px-1.5 py-0.5">
                        seed {item.params.seed}
                      </span>
                      <span className="rounded bg-zinc-100 px-1.5 py-0.5 text-zinc-700">
                        {item.inferenceMs} ms
                      </span>
                    </div>
                  </button>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => triggerDownload(item)}
                      title="Download WAV"
                      className="rounded border border-zinc-200 bg-white p-1.5 text-zinc-600 transition hover:border-zinc-300 hover:text-zinc-900"
                    >
                      <Download className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => removeHistoryEntry(item.id)}
                      title="Remove from history"
                      className="rounded border border-zinc-200 bg-white p-1.5 text-zinc-500 transition hover:border-red-200 hover:bg-red-50 hover:text-red-700"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
