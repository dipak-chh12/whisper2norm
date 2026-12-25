"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Layers } from "lucide-react";
import type { GradCamData } from "@/store/useW2nStore";

interface GradCamPanelProps {
  gradcam: GradCamData;
  durationSec: number;
}

type ViewMode = "overlay" | "gradcam" | "mel";

function thermalRgba(t: number, alphaScale: number): [number, number, number, number] {
  const v = Math.max(0, Math.min(1, t));
  // Smooth acoustic thermal colormap: transparent slate -> cobalt -> crimson -> amber -> bright gold
  let r = 0;
  let g = 0;
  let b = 0;
  if (v < 0.25) {
    const k = v / 0.25;
    r = Math.round(29 * k);
    g = Math.round(78 * k);
    b = Math.round(216 * k);
  } else if (v < 0.55) {
    const k = (v - 0.25) / 0.3;
    r = Math.round(29 + (220 - 29) * k);
    g = Math.round(78 - 40 * k);
    b = Math.round(216 - 178 * k);
  } else if (v < 0.85) {
    const k = (v - 0.55) / 0.3;
    r = Math.round(220 + 35 * k);
    g = Math.round(38 + 142 * k);
    b = Math.round(38 - 20 * k);
  } else {
    const k = (v - 0.85) / 0.15;
    r = 255;
    g = Math.round(180 + 70 * k);
    b = Math.round(18 + 190 * k);
  }
  const a = Math.round(255 * Math.pow(v, 0.75) * alphaScale);
  return [r, g, b, a];
}

export function GradCamPanel({ gradcam, durationSec }: GradCamPanelProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [mode, setMode] = useState<ViewMode>("overlay");
  const [opacity, setOpacity] = useState(0.75);
  const [hoverInfo, setHoverInfo] = useState<{
    timeSec: number;
    freqKhz: number;
    cam: number;
    mel: number;
  } | null>(null);

  const { freq_bins: freqBins, time_bins: timeBins, heatmap, mel, temporal, layer } =
    gradcam;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || freqBins === 0 || timeBins === 0) return;

    canvas.width = timeBins;
    canvas.height = freqBins;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = ctx.createImageData(timeBins, freqBins);
    const data = img.data;

    for (let fIdx = 0; fIdx < freqBins; fIdx++) {
      // Invert Y so low frequencies sit at the bottom and 12 kHz sits at the top
      const srcRow = freqBins - 1 - fIdx;
      const camRow = heatmap[srcRow] || [];
      const melRow = mel[srcRow] || [];

      for (let tIdx = 0; tIdx < timeBins; tIdx++) {
        const p = (fIdx * timeBins + tIdx) * 4;
        const mVal = Math.max(0, Math.min(1, melRow[tIdx] ?? 0));
        const cVal = Math.max(0, Math.min(1, camRow[tIdx] ?? 0));

        if (mode === "mel") {
          const lum = Math.round(248 - mVal * 224);
          data[p] = lum;
          data[p + 1] = lum;
          data[p + 2] = Math.min(255, lum + 6);
          data[p + 3] = 255;
        } else if (mode === "gradcam") {
          const [r, g, b, a] = thermalRgba(cVal, 1.0);
          // Blend over crisp off-white canvas
          const alpha = a / 255;
          data[p] = Math.round(250 * (1 - alpha) + r * alpha);
          data[p + 1] = Math.round(250 * (1 - alpha) + g * alpha);
          data[p + 2] = Math.round(250 * (1 - alpha) + b * alpha);
          data[p + 3] = 255;
        } else {
          const lum = Math.round(248 - mVal * 220);
          const [r, g, b, a] = thermalRgba(cVal, opacity);
          const alpha = a / 255;
          data[p] = Math.round(lum * (1 - alpha) + r * alpha);
          data[p + 1] = Math.round(lum * (1 - alpha) + g * alpha);
          data[p + 2] = Math.round(Math.min(255, lum + 4) * (1 - alpha) + b * alpha);
          data[p + 3] = 255;
        }
      }
    }

    ctx.putImageData(img, 0, 0);
  }, [freqBins, timeBins, heatmap, mel, mode, opacity]);

  const temporalPath = useMemo(() => {
    if (!temporal.length) return "";
    return temporal
      .map((v, i) => {
        const x = (i / Math.max(1, temporal.length - 1)) * 100;
        const y = 32 - Math.max(0, Math.min(1, v)) * 28;
        return `${i === 0 ? "M" : "L"}${x.toFixed(2)},${y.toFixed(2)}`;
      })
      .join(" ");
  }, [temporal]);

  const temporalArea = useMemo(() => {
    if (!temporalPath) return "";
    return `${temporalPath} L100,32 L0,32 Z`;
  }, [temporalPath]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const xRatio = Math.max(
      0,
      Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1))
    );
    const yRatio = Math.max(
      0,
      Math.min(1, (e.clientY - rect.top) / Math.max(rect.height, 1))
    );

    const tIdx = Math.min(timeBins - 1, Math.floor(xRatio * timeBins));
    const fRow = Math.min(freqBins - 1, Math.floor((1 - yRatio) * freqBins));

    setHoverInfo({
      timeSec: xRatio * durationSec,
      freqKhz: (1 - yRatio) * 12,
      cam: heatmap[fRow]?.[tIdx] ?? 0,
      mel: mel[fRow]?.[tIdx] ?? 0,
    });
  };

  return (
    <section className="rounded-lg border border-zinc-200 bg-white p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-100 pb-4">
        <div>
          <div className="flex items-center gap-2">
            <Layers className="h-3.5 w-3.5 text-blue-700" />
            <h4 className="text-sm font-semibold tracking-tight text-zinc-900">
              whisper2normal Grad-CAM &amp; Mel-Spectrogram
            </h4>
            <span className="rounded border border-zinc-200 bg-zinc-50 px-1.5 py-0.5 font-mono text-[10px] text-zinc-600">
              layer: {layer}
            </span>
          </div>
          <p className="mt-0.5 text-xs text-zinc-500">
            Time–frequency attribution at midpoint ODE step (t = 0.5) showing
            regions driving voiced synthesis.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex rounded-md border border-zinc-200 bg-zinc-50 p-0.5">
            {(
              [
                { id: "overlay", label: "Overlay" },
                { id: "gradcam", label: "Grad-CAM" },
                { id: "mel", label: "Mel-Spec" },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setMode(opt.id)}
                className={`rounded px-2.5 py-1 text-[11px] font-medium transition ${
                  mode === opt.id
                    ? "bg-white text-zinc-900 shadow-xs ring-1 ring-zinc-200"
                    : "text-zinc-600 hover:text-zinc-900"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {mode === "overlay" && (
            <div className="flex items-center gap-2">
              <span className="font-mono text-[10px] text-zinc-500">
                CAM {Math.round(opacity * 100)}%
              </span>
              <input
                type="range"
                min={0.1}
                max={1}
                step={0.05}
                value={opacity}
                onChange={(e) => setOpacity(parseFloat(e.target.value))}
                aria-label="Grad-CAM overlay opacity"
                className="swiss-slider w-20"
              />
            </div>
          )}
        </div>
      </div>

      {/* 2D Time-Frequency Spectrogram + Grad-CAM */}
      <div className="mt-4 flex gap-2">
        <div className="flex flex-col justify-between py-0.5 text-right font-mono text-[10px] text-zinc-400">
          <span>12 kHz</span>
          <span>6 kHz</span>
          <span>0 Hz</span>
        </div>

        <div className="min-w-0 flex-1 space-y-2">
          <div className="relative overflow-hidden rounded border border-zinc-200 bg-zinc-50">
            <canvas
              ref={canvasRef}
              onMouseMove={handleMouseMove}
              onMouseLeave={() => setHoverInfo(null)}
              className="block h-44 w-full cursor-crosshair sm:h-52"
              style={{ imageRendering: "auto" }}
            />
            {hoverInfo && (
              <div className="pointer-events-none absolute top-2 right-2 rounded border border-zinc-200 bg-white/95 px-2 py-1 font-mono text-[10px] text-zinc-800 shadow-xs">
                t {hoverInfo.timeSec.toFixed(2)}s · f {hoverInfo.freqKhz.toFixed(1)} kHz ·
                cam {hoverInfo.cam.toFixed(2)} · mel {hoverInfo.mel.toFixed(2)}
              </div>
            )}
          </div>

          {/* Aligned Temporal Attribution Curve */}
          <div>
            <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-zinc-400">
              <span>Temporal Grad-CAM Attribution</span>
              <span>
                0.00 s → {durationSec.toFixed(2)} s
              </span>
            </div>
            <svg
              viewBox="0 0 100 34"
              preserveAspectRatio="none"
              className="h-9 w-full rounded border border-zinc-200 bg-zinc-50/60"
            >
              {temporalArea && (
                <path d={temporalArea} fill="rgba(29, 78, 216, 0.14)" />
              )}
              {temporalPath && (
                <path
                  d={temporalPath}
                  fill="none"
                  stroke="#1d4ed8"
                  strokeWidth={0.9}
                  vectorEffect="non-scaling-stroke"
                />
              )}
            </svg>
          </div>
        </div>
      </div>

      {/* Colorbar Legend */}
      <div className="mt-3 flex items-center justify-between border-t border-zinc-100 pt-2.5 font-mono text-[10px] text-zinc-500">
        <span>Low attribution (0.0)</span>
        <div
          className="mx-3 h-2 flex-1 rounded-full border border-zinc-200"
          style={{
            background:
              "linear-gradient(90deg, #fafafa 0%, #1d4ed8 25%, #dc2626 55%, #f59e0b 85%, #fef08a 100%)",
          }}
        />
        <span>High attribution (1.0)</span>
      </div>
    </section>
  );
}
