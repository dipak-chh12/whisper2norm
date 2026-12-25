"use client";

import React, { useState } from "react";
import { AudioDropRecorder } from "@/components/AudioDropRecorder";
import { ControlBar } from "@/components/ControlBar";
import { ResultComparison } from "@/components/ResultComparison";
import { SamplesShowcase } from "@/components/SamplesShowcase";
import { MetricsPanel } from "@/components/MetricsPanel";
import { useW2nStore } from "@/store/useW2nStore";

type TabId = "studio" | "samples" | "metrics";

const TABS: { id: TabId; label: string }[] = [
  { id: "studio", label: "Studio" },
  { id: "samples", label: "A/B Samples" },
  { id: "metrics", label: "Metrics" },
];

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<TabId>("studio");

  const whisperFile = useW2nStore((s) => s.whisperFile);
  const whisperUrl = useW2nStore((s) => s.whisperUrl);
  const whisperDurationSec = useW2nStore((s) => s.whisperDurationSec);
  const setWhisperFile = useW2nStore((s) => s.setWhisperFile);
  const clearWhisperFile = useW2nStore((s) => s.clearWhisperFile);

  const isConverting = useW2nStore((s) => s.isConverting);

  return (
    <div className="min-h-screen bg-[#FAFAFA] text-zinc-900">
      {/* Top Header */}
      <header className="border-b border-zinc-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-col gap-4 px-4 py-5 sm:px-6 md:flex-row md:items-end md:justify-between">
          <div>
            <div className="flex items-center gap-2.5">
              <h1 className="text-xl font-semibold tracking-tight text-zinc-950">
                whisper2normal
              </h1>
              <span className="rounded border border-zinc-200 bg-zinc-50 px-1.5 py-0.5 font-mono text-[10px] font-medium text-zinc-600">
                v1 · ep26
              </span>
            </div>
            <p className="mt-1 font-mono text-[11px] text-zinc-500">
              OT-CFM · Whisper Base · Vocos 24 kHz
            </p>
          </div>

          <nav
            aria-label="Primary navigation"
            className="inline-flex w-full rounded-md border border-zinc-200 bg-zinc-50 p-1 sm:w-auto"
          >
            {TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex-1 rounded px-3.5 py-1.5 text-xs font-medium whitespace-nowrap transition sm:flex-initial ${
                    active
                      ? "bg-white text-zinc-950 shadow-xs ring-1 ring-zinc-200"
                      : "text-zinc-600 hover:text-zinc-900"
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6 sm:py-8">
        {activeTab === "studio" && (
          <div className="space-y-5">
            <AudioDropRecorder
              kind="whisper"
              title="Whisper Input"
              subtitle="Upload or record whispered speech to convert directly into natural voiced speech."
              file={whisperFile}
              objectUrl={whisperUrl}
              durationSec={whisperDurationSec}
              onFileSelect={setWhisperFile}
              onClear={clearWhisperFile}
              disabled={isConverting}
            />

            <ControlBar />

            <ResultComparison />
          </div>
        )}

        {activeTab === "samples" && <SamplesShowcase />}

        {activeTab === "metrics" && <MetricsPanel />}
      </main>
    </div>
  );
}
