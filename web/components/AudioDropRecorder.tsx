"use client";

import React, { useEffect, useRef, useState } from "react";
import { Mic, RefreshCw, Square, Trash2, Upload, AlertCircle } from "lucide-react";
import { WaveformPlayer } from "@/components/WaveformPlayer";

const MAX_FILE_BYTES = 15 * 1024 * 1024;
const MAX_DURATION_SEC = 15;
const ALLOWED_EXT = /\.(wav|mp3|m4a|webm|ogg)$/i;

interface AudioDropRecorderProps {
  kind: "whisper" | "ref";
  title: string;
  subtitle: string;
  helperTip?: string;
  file: File | null;
  objectUrl: string | null;
  durationSec: number | null;
  onFileSelect: (file: File, durationSec: number | null) => void;
  onClear: () => void;
  disabled?: boolean;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatDuration(sec: number | null): string {
  if (sec === null || !Number.isFinite(sec)) return "—";
  return `${sec.toFixed(2)} s`;
}

function formatTimer(ms: number): string {
  const totalSec = ms / 1000;
  const mins = Math.floor(totalSec / 60);
  const secs = (totalSec % 60).toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${secs}`;
}

async function probeAudioDuration(file: File): Promise<number | null> {
  const fromAudioTag = await new Promise<number | null>((resolve) => {
    const url = URL.createObjectURL(file);
    const audio = new Audio();
    const cleanup = () => {
      URL.revokeObjectURL(url);
    };
    audio.preload = "metadata";
    audio.onloadedmetadata = () => {
      const dur =
        Number.isFinite(audio.duration) && audio.duration > 0
          ? audio.duration
          : null;
      cleanup();
      resolve(dur);
    };
    audio.onerror = () => {
      cleanup();
      resolve(null);
    };
    audio.src = url;
  });
  if (fromAudioTag !== null) return fromAudioTag;

  if (typeof window === "undefined") return null;
  const Ctx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext;
  if (!Ctx) return null;

  const ctx = new Ctx();
  try {
    const decoded = await ctx.decodeAudioData(await file.arrayBuffer());
    return Number.isFinite(decoded.duration) ? decoded.duration : null;
  } catch {
    return null;
  } finally {
    void ctx.close().catch(() => {});
  }
}

async function detectAudioFormat(
  blob: Blob,
  fallbackMime: string
): Promise<{ ext: string; mime: string }> {
  try {
    const head = new Uint8Array(await blob.slice(0, 12).arrayBuffer());
    if (
      head.length >= 12 &&
      head[0] === 0x52 &&
      head[1] === 0x49 &&
      head[2] === 0x46 &&
      head[3] === 0x46
    ) {
      return { ext: "wav", mime: "audio/wav" };
    }
    if (
      head.length >= 8 &&
      head[4] === 0x66 &&
      head[5] === 0x74 &&
      head[6] === 0x79 &&
      head[7] === 0x70
    ) {
      return { ext: "m4a", mime: "audio/mp4" };
    }
    if (
      head.length >= 4 &&
      head[0] === 0x1a &&
      head[1] === 0x45 &&
      head[2] === 0xdf &&
      head[3] === 0xa3
    ) {
      return { ext: "webm", mime: "audio/webm" };
    }
    if (
      head.length >= 4 &&
      head[0] === 0x4f &&
      head[1] === 0x67 &&
      head[2] === 0x67 &&
      head[3] === 0x53
    ) {
      return { ext: "ogg", mime: "audio/ogg" };
    }
  } catch {
    // Fall through to MIME check
  }

  const m = fallbackMime.toLowerCase();
  if (m.includes("mp4") || m.includes("m4a") || m.includes("aac")) {
    return { ext: "m4a", mime: "audio/mp4" };
  }
  if (m.includes("ogg")) return { ext: "ogg", mime: "audio/ogg" };
  if (m.includes("wav")) return { ext: "wav", mime: "audio/wav" };
  return { ext: "webm", mime: "audio/webm" };
}

function encodeMonoWav16k(
  channels: Float32Array[],
  origSampleRate: number
): Blob {
  const targetSr = 16000;
  const srcLen = channels[0]?.length ?? 0;
  const numChannels = channels.length;

  const mono = new Float32Array(srcLen);
  for (let c = 0; c < numChannels; c++) {
    const ch = channels[c];
    for (let i = 0; i < srcLen; i++) {
      mono[i] += ch[i] / numChannels;
    }
  }

  let resampled: Float32Array;
  if (origSampleRate === targetSr || srcLen === 0) {
    resampled = mono;
  } else {
    const outLen = Math.max(1, Math.round((srcLen * targetSr) / origSampleRate));
    resampled = new Float32Array(outLen);
    const ratio = (srcLen - 1) / Math.max(1, outLen - 1);
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = mono[idx] ?? 0;
      const b = mono[Math.min(srcLen - 1, idx + 1)] ?? a;
      resampled[i] = a + frac * (b - a);
    }
  }

  const dataBytes = resampled.length * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buf);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, targetSr, true);
  view.setUint32(28, targetSr * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < resampled.length; i++) {
    const clamped = Math.max(-1, Math.min(1, resampled[i]));
    view.setInt16(
      offset,
      clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff,
      true
    );
    offset += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

async function transcodeBlobToWav(
  blob: Blob
): Promise<{ blob: Blob; durationSec: number } | null> {
  if (typeof window === "undefined") return null;
  const Ctx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext;
  if (!Ctx) return null;

  const ctx = new Ctx();
  try {
    const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
    const channels: Float32Array[] = [];
    for (let c = 0; c < decoded.numberOfChannels; c++) {
      channels.push(decoded.getChannelData(c));
    }
    const wavBlob = encodeMonoWav16k(channels, decoded.sampleRate);
    return { blob: wavBlob, durationSec: decoded.duration };
  } catch {
    return null;
  } finally {
    void ctx.close().catch(() => {});
  }
}

export function AudioDropRecorder({
  kind,
  title,
  subtitle,
  helperTip,
  file,
  objectUrl,
  durationSec,
  onFileSelect,
  onClear,
  disabled = false,
}: AudioDropRecorderProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);

  const [isDragging, setIsDragging] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recordMs, setRecordMs] = useState(0);
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
      }
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
        mediaRecorderRef.current.stop();
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  const handleIncomingFile = async (incoming: File) => {
    setLocalError(null);
    if (incoming.size === 0) {
      setLocalError("Selected file is empty.");
      return;
    }
    if (incoming.size > MAX_FILE_BYTES) {
      setLocalError(
        `File exceeds 15 MB limit (${formatBytes(incoming.size)}).`
      );
      return;
    }
    const validType =
      incoming.type.startsWith("audio/") || ALLOWED_EXT.test(incoming.name);
    if (!validType) {
      setLocalError(
        "Unsupported format. Use .wav, .mp3, .m4a, .webm, or .ogg."
      );
      return;
    }

    const dur = await probeAudioDuration(incoming);
    if (dur !== null && dur > MAX_DURATION_SEC) {
      setLocalError(
        `Audio clip is ${dur.toFixed(1)}s — maximum allowed is ${MAX_DURATION_SEC} seconds.`
      );
      return;
    }
    onFileSelect(incoming, dur);
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files?.[0];
    e.target.value = "";
    if (selected) {
      await handleIncomingFile(selected);
    }
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled || isRecording) return;
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) {
      await handleIncomingFile(dropped);
    }
  };

  const startRecording = async () => {
    setLocalError(null);
    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices ||
      !navigator.mediaDevices.getUserMedia
    ) {
      setLocalError("Microphone recording is not supported in this browser.");
      return;
    }
    if (typeof MediaRecorder === "undefined") {
      setLocalError("MediaRecorder API is unavailable in this browser.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const mimeCandidates = [
        "audio/webm;codecs=opus",
        "audio/webm",
        "audio/mp4",
        "audio/ogg;codecs=opus",
      ];
      const chosenMime =
        mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) || "";

      const recorder = chosenMime
        ? new MediaRecorder(stream, { mimeType: chosenMime })
        : new MediaRecorder(stream);

      chunksRef.current = [];
      mediaRecorderRef.current = recorder;

      const startedAt = Date.now();
      setRecordMs(0);
      setIsRecording(true);

      timerRef.current = window.setInterval(() => {
        const elapsed = Date.now() - startedAt;
        setRecordMs(elapsed);
        if (elapsed >= MAX_DURATION_SEC * 1000 && recorder.state !== "inactive") {
          recorder.stop();
        }
      }, 100);

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          chunksRef.current.push(ev.data);
        }
      };

      recorder.onstop = async () => {
        if (timerRef.current !== null) {
          window.clearInterval(timerRef.current);
          timerRef.current = null;
        }
        const elapsedSec = Math.max(0.1, (Date.now() - startedAt) / 1000);
        stream.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
        setIsRecording(false);

        const chunkMime = chunksRef.current.find((c) => c.type)?.type || "";
        const rawMime = recorder.mimeType || chunkMime || chosenMime || "";
        const rawBlob = new Blob(chunksRef.current, {
          type: rawMime || "application/octet-stream",
        });
        if (rawBlob.size === 0) {
          setLocalError("Recording produced empty audio. Please try again.");
          return;
        }
        if (rawBlob.size > MAX_FILE_BYTES) {
          setLocalError("Recording exceeded the 15 MB limit.");
          return;
        }

        const stamp = new Date()
          .toISOString()
          .replace(/[:.]/g, "-")
          .slice(11, 19);

        // Convert browser recordings (iOS Safari MP4/AAC, WebM, etc.) into a clean 16 kHz mono WAV
        const transcoded = await transcodeBlobToWav(rawBlob);
        let recFile: File;
        let knownDuration: number | null = null;

        if (transcoded) {
          recFile = new File([transcoded.blob], `${kind}-mic-${stamp}.wav`, {
            type: "audio/wav",
          });
          knownDuration = transcoded.durationSec;
        } else {
          const detected = await detectAudioFormat(rawBlob, rawMime);
          const typedBlob = new Blob([rawBlob], { type: detected.mime });
          recFile = new File(
            [typedBlob],
            `${kind}-mic-${stamp}.${detected.ext}`,
            { type: detected.mime }
          );
        }

        const probedDur = knownDuration ?? (await probeAudioDuration(recFile));
        const finalDur = probedDur ?? elapsedSec;
        if (finalDur > MAX_DURATION_SEC + 0.25) {
          setLocalError(
            `Recording is ${finalDur.toFixed(1)}s — maximum allowed is ${MAX_DURATION_SEC} seconds.`
          );
          return;
        }
        onFileSelect(recFile, Math.min(finalDur, MAX_DURATION_SEC));
      };

      recorder.start();
    } catch (err) {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      setIsRecording(false);
      if (err instanceof DOMException) {
        if (
          err.name === "NotAllowedError" ||
          err.name === "PermissionDeniedError"
        ) {
          setLocalError(
            "Microphone permission denied. Allow mic access in browser settings or upload an audio file."
          );
          return;
        }
        if (err.name === "NotFoundError") {
          setLocalError("No microphone device was found.");
          return;
        }
      }
      setLocalError(
        err instanceof Error ? err.message : "Could not access microphone."
      );
    }
  };

  const stopRecording = () => {
    if (
      mediaRecorderRef.current &&
      mediaRecorderRef.current.state !== "inactive"
    ) {
      mediaRecorderRef.current.stop();
    }
  };

  return (
    <section className="flex flex-col justify-between rounded-lg border border-zinc-200 bg-white p-5">
      <div>
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <span className="font-mono text-[11px] uppercase tracking-wider text-zinc-400">
                {kind === "whisper" ? "01 / Source" : "02 / Target"}
              </span>
            </div>
            <h2 className="mt-1 text-base font-semibold tracking-tight text-zinc-900">
              {title}
            </h2>
            <p className="mt-0.5 text-xs text-zinc-500">{subtitle}</p>
          </div>

          {file && !isRecording && (
            <span className="shrink-0 rounded border border-zinc-200 bg-zinc-50 px-2 py-1 font-mono text-xs font-medium text-zinc-700">
              {formatDuration(durationSec)}
            </span>
          )}
        </div>

        <input
          ref={inputRef}
          type="file"
          accept=".wav,.mp3,.m4a,.webm,.ogg,audio/*"
          className="hidden"
          onChange={handleFileChange}
          disabled={disabled || isRecording}
        />

        {isRecording ? (
          <div className="mt-4 flex flex-col items-center justify-center rounded-md border border-red-200 bg-red-50/40 px-4 py-7 text-center">
            <div className="flex items-center gap-2.5">
              <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-red-600" />
              <span className="text-xs font-medium uppercase tracking-wider text-red-700">
                Recording Live
              </span>
              <span className="font-mono text-sm font-medium text-zinc-900">
                {formatTimer(recordMs)}
              </span>
            </div>
            <button
              type="button"
              onClick={stopRecording}
              className="mt-4 inline-flex items-center gap-1.5 rounded-md bg-zinc-900 px-3.5 py-2 text-xs font-medium text-white transition hover:bg-zinc-800"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Stop &amp; Save
            </button>
          </div>
        ) : file && objectUrl ? (
          <div className="mt-4 rounded-md border border-zinc-200 bg-zinc-50/60 p-3.5">
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <p className="truncate text-xs font-medium text-zinc-900">
                  {file.name}
                </p>
                <p className="mt-0.5 font-mono text-[11px] text-zinc-500">
                  {formatBytes(file.size)}
                </p>
              </div>
              <div className="flex shrink-0 items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => inputRef.current?.click()}
                  disabled={disabled}
                  className="inline-flex items-center gap-1 rounded border border-zinc-200 bg-white px-2.5 py-1 text-xs font-medium text-zinc-700 transition hover:border-zinc-300 hover:bg-zinc-50 disabled:opacity-50"
                >
                  <RefreshCw className="h-3 w-3" />
                  Replace
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setLocalError(null);
                    onClear();
                  }}
                  disabled={disabled}
                  aria-label={`Clear ${title}`}
                  className="inline-flex items-center gap-1 rounded border border-zinc-200 bg-white px-2 py-1 text-xs font-medium text-zinc-600 transition hover:border-red-200 hover:bg-red-50 hover:text-red-700 disabled:opacity-50"
                >
                  <Trash2 className="h-3 w-3" />
                  Clear
                </button>
              </div>
            </div>

            <div className="mt-3">
              <WaveformPlayer src={objectUrl} accent="zinc" />
            </div>
          </div>
        ) : (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              if (!disabled) setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            className={`mt-4 flex flex-col items-center justify-center rounded-md border border-dashed px-4 py-6 text-center transition ${
              isDragging
                ? "border-blue-600 bg-blue-50/40"
                : "border-zinc-300 bg-zinc-50/40 hover:border-zinc-400"
            }`}
          >
            <Upload className="h-5 w-5 text-zinc-400" />
            <p className="mt-2 text-xs font-medium text-zinc-700">
              Drop audio file or{" "}
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                disabled={disabled}
                className="text-blue-700 underline decoration-blue-300 underline-offset-2 hover:text-blue-800"
              >
                browse
              </button>
            </p>
            <p className="mt-1 font-mono text-[11px] text-zinc-400">
              .wav .mp3 .m4a .webm .ogg · max 15 s · max 15 MB
            </p>

            <div className="mt-3.5 flex items-center gap-2">
              <button
                type="button"
                onClick={startRecording}
                disabled={disabled}
                className="inline-flex items-center gap-1.5 rounded-md border border-zinc-200 bg-white px-3 py-1.5 text-xs font-medium text-zinc-800 transition hover:border-zinc-300 hover:bg-zinc-50 disabled:opacity-50"
              >
                <Mic className="h-3.5 w-3.5 text-zinc-600" />
                Record Mic
              </button>
            </div>
          </div>
        )}

        {localError && (
          <div className="mt-3 flex items-start gap-2 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{localError}</span>
          </div>
        )}
      </div>

      {helperTip && (
        <p className="mt-3 border-t border-zinc-100 pt-2.5 text-[11px] text-zinc-500">
          Tip: {helperTip}
        </p>
      )}
    </section>
  );
}
