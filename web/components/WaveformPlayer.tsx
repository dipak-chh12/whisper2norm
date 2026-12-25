"use client";

import React, { useEffect, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";

interface WaveformPlayerProps {
  src: string;
  accent?: "blue" | "zinc";
  barCount?: number;
  compact?: boolean;
  onPlay?: () => void;
  registerAudio?: (el: HTMLAudioElement | null) => void;
}

function formatClock(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0.00 s";
  return `${sec.toFixed(2)} s`;
}

export function WaveformPlayer({
  src,
  accent = "zinc",
  barCount = 120,
  compact = false,
  onPlay,
  registerAudio,
}: WaveformPlayerProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const registerRef = useRef(registerAudio);
  const [peaks, setPeaks] = useState<number[] | null>(null);
  const [decodeFailed, setDecodeFailed] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  useEffect(() => {
    registerRef.current = registerAudio;
  }, [registerAudio]);

  useEffect(() => {
    registerRef.current?.(audioRef.current);
    return () => {
      registerRef.current?.(null);
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    let audioCtx: AudioContext | null = null;

    async function decodePeaks() {
      setDecodeFailed(false);
      setIsPlaying(false);
      setCurrentTime(0);

      if (typeof window === "undefined") return;
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;
      if (!Ctx) {
        setDecodeFailed(true);
        return;
      }

      try {
        const res = await fetch(src);
        const buf = await res.arrayBuffer();
        audioCtx = new Ctx();
        const decoded = await audioCtx.decodeAudioData(buf);
        if (cancelled) return;

        const ch = decoded.getChannelData(0);
        const step = Math.max(1, Math.floor(ch.length / barCount));
        const raw: number[] = [];
        let maxPeak = 0;

        for (let i = 0; i < barCount; i++) {
          const start = i * step;
          const end = Math.min(ch.length, start + step);
          let peak = 0;
          for (let j = start; j < end; j++) {
            const v = Math.abs(ch[j]);
            if (v > peak) peak = v;
          }
          if (peak > maxPeak) maxPeak = peak;
          raw.push(peak);
        }

        const scale = maxPeak > 1e-5 ? maxPeak : 1;
        const normalized = raw.map((v) => Math.max(0.06, v / scale));
        setPeaks(normalized);
        setDuration(decoded.duration);
      } catch {
        if (!cancelled) {
          setDecodeFailed(true);
        }
      } finally {
        if (audioCtx) {
          void audioCtx.close().catch(() => {});
        }
      }
    }

    void decodePeaks();
    return () => {
      cancelled = true;
    };
  }, [src, barCount]);

  const togglePlay = async () => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      try {
        await el.play();
      } catch {
        // Ignore browser autoplay rejection
      }
    } else {
      el.pause();
    }
  };

  const handleSeek = (e: React.MouseEvent<SVGSVGElement>) => {
    const el = audioRef.current;
    if (!el || !duration || !Number.isFinite(duration)) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(
      0,
      Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1))
    );
    el.currentTime = ratio * duration;
    setCurrentTime(el.currentTime);
  };

  const progress =
    duration > 0 && Number.isFinite(duration)
      ? Math.max(0, Math.min(1, currentTime / duration))
      : 0;

  const activeColor = accent === "blue" ? "#1d4ed8" : "#18181b";
  const heightClass = compact ? "h-9" : "h-11";

  return (
    <div className="space-y-1.5">
      <audio
        ref={audioRef}
        src={src}
        preload="metadata"
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setDuration(d);
        }}
        onTimeUpdate={(e) => {
          setCurrentTime(e.currentTarget.currentTime);
        }}
        onPlay={() => {
          setIsPlaying(true);
          onPlay?.();
        }}
        onPause={() => setIsPlaying(false)}
        onEnded={() => {
          setIsPlaying(false);
          setCurrentTime(0);
        }}
        controls={decodeFailed}
        className={decodeFailed ? "w-full" : "hidden"}
      />

      {!decodeFailed && (
        <div className="flex items-center gap-2.5 rounded-md border border-zinc-200 bg-white px-2.5 py-2">
          <button
            type="button"
            onClick={() => void togglePlay()}
            aria-label={isPlaying ? "Pause audio" : "Play audio"}
            className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-full border transition ${
              accent === "blue"
                ? "border-blue-700 bg-blue-700 text-white hover:bg-blue-800"
                : "border-zinc-900 bg-zinc-900 text-white hover:bg-zinc-800"
            }`}
          >
            {isPlaying ? (
              <Pause className="h-3.5 w-3.5 fill-current" />
            ) : (
              <Play className="ml-0.5 h-3.5 w-3.5 fill-current" />
            )}
          </button>

          <svg
            viewBox={`0 0 ${barCount} 40`}
            preserveAspectRatio="none"
            onClick={handleSeek}
            role="slider"
            aria-label="Audio waveform seek bar"
            aria-valuemin={0}
            aria-valuemax={Math.round(duration * 100) / 100}
            aria-valuenow={Math.round(currentTime * 100) / 100}
            className={`${heightClass} w-full cursor-pointer select-none`}
          >
            {(peaks ?? Array.from({ length: barCount }, () => 0.12)).map(
              (amp, idx) => {
                const barH = Math.max(2.4, amp * 36);
                const y = (40 - barH) / 2;
                const played = idx / barCount <= progress;
                return (
                  <rect
                    key={idx}
                    x={idx + 0.18}
                    y={y}
                    width={0.64}
                    height={barH}
                    rx={0.25}
                    fill={played ? activeColor : "#d4d4d8"}
                  />
                );
              }
            )}
            {progress > 0 && progress < 1 && (
              <line
                x1={progress * barCount}
                y1={0}
                x2={progress * barCount}
                y2={40}
                stroke={activeColor}
                strokeWidth={0.5}
              />
            )}
          </svg>

          <span className="shrink-0 font-mono text-[10px] tabular-nums text-zinc-500">
            {formatClock(currentTime)} / {formatClock(duration)}
          </span>
        </div>
      )}
    </div>
  );
}
