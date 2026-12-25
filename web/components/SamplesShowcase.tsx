"use client";

import React, { useEffect, useRef, useState } from "react";
import { Award, Volume2 } from "lucide-react";
import { fetchMetricsRows, type MetricRow } from "@/lib/metrics";
import { WaveformPlayer } from "@/components/WaveformPlayer";

interface SpeakerUtterance {
  id: string;
  label: string;
  speaker: string;
  utteranceId: string;
  method: string;
  prefix: string;
  note: string;
}

const SPEAKERS: SpeakerUtterance[] = [
  {
    id: "p345",
    label: "p345 · LPC",
    speaker: "p345",
    utteranceId: "p345_017",
    method: "LPC",
    prefix: "p345_p345_017_lpc",
    note: "Unseen validation speaker · LPC pseudo-whisper synthesis",
  },
  {
    id: "p347",
    label: "p347 · Glottal",
    speaker: "p347",
    utteranceId: "p347_002",
    method: "Glottal",
    prefix: "p347_p347_002_glottal",
    note: "Unseen validation speaker · Glottal noise excitation whisper",
  },
  {
    id: "p351",
    label: "p351 · Parselmouth",
    speaker: "p351",
    utteranceId: "p351_001",
    method: "Parselmouth",
    prefix: "p351_p351_001_parselmouth",
    note: "Unseen validation speaker · Parselmouth formant-shifted whisper",
  },
];

interface CheckpointSpec {
  key: string;
  title: string;
  fileSuffix: string;
  epoch: number;
  tag: string;
  isBest?: boolean;
}

const CHECKPOINTS: CheckpointSpec[] = [
  {
    key: "ema_ep10",
    title: "EMA · Epoch 10",
    fileSuffix: "ema_ep10_ep10.wav",
    epoch: 10,
    tag: "ema_ep10",
  },
  {
    key: "ema_ep15",
    title: "EMA · Epoch 15",
    fileSuffix: "ema_ep15_ep15.wav",
    epoch: 15,
    tag: "ema_ep15",
  },
  {
    key: "ema_ep20",
    title: "EMA · Epoch 20",
    fileSuffix: "ema_ep20_ep20.wav",
    epoch: 20,
    tag: "ema_ep20",
  },
  {
    key: "ema_ep25",
    title: "EMA · Epoch 25",
    fileSuffix: "ema_ep25_ep25.wav",
    epoch: 25,
    tag: "ema_ep25",
  },
  {
    key: "best_ep26",
    title: "Best · Epoch 26",
    fileSuffix: "best_ep26.wav",
    epoch: 26,
    tag: "best_ep26",
    isBest: true,
  },
  {
    key: "last_ep30",
    title: "Last · Epoch 30",
    fileSuffix: "last_ep30.wav",
    epoch: 30,
    tag: "last_ep30",
  },
];

export function SamplesShowcase() {
  const [selectedId, setSelectedId] = useState<string>(SPEAKERS[0].id);
  const [activeAudioKey, setActiveAudioKey] = useState<string | null>(null);
  const [metricsByEpoch, setMetricsByEpoch] = useState<Record<number, MetricRow>>({});
  const audioRefs = useRef<Record<string, HTMLAudioElement | null>>({});

  useEffect(() => {
    let mounted = true;
    fetchMetricsRows()
      .then((rows) => {
        if (!mounted) return;
        const map: Record<number, MetricRow> = {};
        for (const r of rows) {
          map[r.epoch] = r;
        }
        setMetricsByEpoch(map);
      })
      .catch(() => {
        // Gracefully show samples without CSV metadata if unavailable
      });
    return () => {
      mounted = false;
    };
  }, []);

  const current =
    SPEAKERS.find((s) => s.id === selectedId) ?? SPEAKERS[0];

  const handlePlay = (key: string) => {
    setActiveAudioKey(key);
    for (const [k, el] of Object.entries(audioRefs.current)) {
      if (k !== key && el && !el.paused) {
        el.pause();
      }
    }
  };

  return (
    <div className="space-y-6">
      {/* Speaker Tabs */}
      <div className="rounded-lg border border-zinc-200 bg-white p-5">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
          <div>
            <h2 className="text-sm font-semibold tracking-tight text-zinc-900">
              Unseen Validation Speakers — Checkpoint Progression
            </h2>
            <p className="mt-0.5 text-xs text-zinc-500">
              Compare raw whisper input, clean 24 kHz ground truth, and EMA
              checkpoints across training epochs (no backend required).
            </p>
          </div>

          <div
            role="tablist"
            aria-label="Validation speaker utterances"
            className="inline-flex flex-wrap gap-1.5 rounded-md border border-zinc-200 bg-zinc-50 p-1"
          >
            {SPEAKERS.map((spk) => {
              const active = spk.id === current.id;
              return (
                <button
                  key={spk.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => {
                    setSelectedId(spk.id);
                    setActiveAudioKey(null);
                  }}
                  className={`rounded px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? "bg-white text-zinc-900 shadow-xs ring-1 ring-zinc-200"
                      : "text-zinc-600 hover:text-zinc-900"
                  }`}
                >
                  {spk.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-zinc-100 pt-3 font-mono text-[11px] text-zinc-500">
          <span className="rounded bg-zinc-100 px-2 py-0.5 text-zinc-700">
            speaker: {current.speaker}
          </span>
          <span className="rounded bg-zinc-100 px-2 py-0.5 text-zinc-700">
            utterance: {current.utteranceId}
          </span>
          <span className="rounded bg-zinc-100 px-2 py-0.5 text-zinc-700">
            method: {current.method}
          </span>
          <span className="text-zinc-400">· {current.note}</span>
        </div>
      </div>

      {/* Reference Pair: 0_whisper & 1_clean */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div
          className={`rounded-lg border bg-white p-4 transition ${
            activeAudioKey === `${current.id}-0_whisper`
              ? "border-zinc-900"
              : "border-zinc-200"
          }`}
        >
          <div className="mb-3 flex items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <Volume2 className="h-3.5 w-3.5 text-zinc-500" />
                <span className="font-mono text-xs font-semibold text-zinc-900">
                  0_whisper
                </span>
              </div>
              <p className="mt-0.5 text-[11px] text-zinc-500">
                Input whispered speech (16 kHz)
              </p>
            </div>
            <span className="rounded border border-zinc-200 bg-zinc-50 px-2 py-0.5 font-mono text-[10px] text-zinc-600">
              SOURCE
            </span>
          </div>
          <WaveformPlayer
            src={`/samples/${current.prefix}_0_whisper.wav`}
            accent="zinc"
            barCount={100}
            compact
            registerAudio={(el) => {
              audioRefs.current[`${current.id}-0_whisper`] = el;
            }}
            onPlay={() => handlePlay(`${current.id}-0_whisper`)}
          />
        </div>

        <div
          className={`rounded-lg border bg-white p-4 transition ${
            activeAudioKey === `${current.id}-1_clean`
              ? "border-zinc-900"
              : "border-zinc-200"
          }`}
        >
          <div className="mb-3 flex items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <Volume2 className="h-3.5 w-3.5 text-zinc-700" />
                <span className="font-mono text-xs font-semibold text-zinc-900">
                  1_clean
                </span>
              </div>
              <p className="mt-0.5 text-[11px] text-zinc-500">
                Ground truth normal speech (24 kHz)
              </p>
            </div>
            <span className="rounded border border-zinc-200 bg-zinc-900 px-2 py-0.5 font-mono text-[10px] text-white">
              TARGET GT
            </span>
          </div>
          <WaveformPlayer
            src={`/samples/${current.prefix}_1_clean.wav`}
            accent="zinc"
            barCount={100}
            compact
            registerAudio={(el) => {
              audioRefs.current[`${current.id}-1_clean`] = el;
            }}
            onPlay={() => handlePlay(`${current.id}-1_clean`)}
          />
        </div>
      </div>

      {/* Checkpoint Outputs Grid */}
      <div className="rounded-lg border border-zinc-200 bg-white p-5">
        <div className="mb-4 flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
            Model Checkpoint Outputs (24 kHz Vocos)
          </h3>
          <span className="font-mono text-[11px] text-zinc-400">
            W_WH 1.5 · W_SPK 2.0 · 32 steps
          </span>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
          {CHECKPOINTS.map((ckpt) => {
            const metric = metricsByEpoch[ckpt.epoch];
            const audioKey = `${current.id}-${ckpt.key}`;
            const isActive = activeAudioKey === audioKey;
            const isBestRow = Boolean(ckpt.isBest || metric?.is_best === 1);

            return (
              <div
                key={ckpt.key}
                className={`rounded-md border p-4 transition ${
                  isBestRow
                    ? isActive
                      ? "border-blue-700 bg-blue-50/40"
                      : "border-blue-200 bg-blue-50/20"
                    : isActive
                    ? "border-zinc-900 bg-zinc-50/70"
                    : "border-zinc-200 bg-zinc-50/40"
                }`}
              >
                <div className="mb-3 flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-xs font-semibold text-zinc-900">
                        {ckpt.tag}
                      </span>
                      {isBestRow && (
                        <span className="inline-flex items-center gap-1 rounded bg-blue-700 px-1.5 py-0.5 font-mono text-[10px] font-medium text-white">
                          <Award className="h-2.5 w-2.5" />
                          BEST
                        </span>
                      )}
                    </div>
                    <p className="mt-0.5 text-[11px] text-zinc-500">
                      {ckpt.title}
                    </p>
                  </div>

                  {metric && (
                    <span className="shrink-0 rounded border border-zinc-200 bg-white px-2 py-0.5 font-mono text-[10px] text-zinc-700">
                      val {metric.val_loss.toFixed(4)}
                    </span>
                  )}
                </div>

                <WaveformPlayer
                  src={`/samples/${current.prefix}_${ckpt.fileSuffix}`}
                  accent={isBestRow ? "blue" : "zinc"}
                  barCount={80}
                  compact
                  registerAudio={(el) => {
                    audioRefs.current[audioKey] = el;
                  }}
                  onPlay={() => handlePlay(audioKey)}
                />
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
