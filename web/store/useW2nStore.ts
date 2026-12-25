import { create } from "zustand";
import { Client } from "@gradio/client";

export const HF_SPACE_ID =
  process.env.NEXT_PUBLIC_HF_SPACE_ID?.trim() || "dip999999/whisper2norm";

export type ConversionStatus =
  | "idle"
  | "uploading"
  | "queued+converting"
  | "done"
  | "error";

export interface ConversionParams {
  wWh: number;
  steps: number;
  applyHpf: boolean;
  seed: number;
}

export interface GradCamData {
  layer: string;
  freq_bins: number;
  time_bins: number;
  heatmap: number[][];
  mel: number[][];
  temporal: number[];
}

export interface ConversionEntry {
  id: string;
  createdAt: string;
  whisperName: string;
  whisperUrl: string;
  whisperDurationSec: number | null;
  outputUrl: string;
  inferenceMs: number;
  durationSec: number;
  sampleRate: number;
  params: ConversionParams;
  gradcam?: GradCamData | null;
}

interface W2nState {
  whisperFile: File | null;
  whisperUrl: string | null;
  whisperDurationSec: number | null;

  params: ConversionParams;
  conversionStatus: ConversionStatus;
  isConverting: boolean;
  error: string | null;

  currentResult: ConversionEntry | null;
  history: ConversionEntry[];

  setWhisperFile: (file: File, durationSec: number | null) => void;
  clearWhisperFile: () => void;

  updateParams: (patch: Partial<ConversionParams>) => void;
  clearError: () => void;

  selectHistoryEntry: (id: string) => void;
  removeHistoryEntry: (id: string) => void;
  clearHistory: () => void;

  convertAudio: () => Promise<void>;
}

const DEFAULT_PARAMS: ConversionParams = {
  wWh: 1.5,
  steps: 32,
  applyHpf: true,
  seed: 42,
};

function safeRevoke(url: string | null | undefined) {
  if (url && typeof URL !== "undefined") {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore already revoked URLs
    }
  }
}

function normalizeErrorText(val: unknown): string {
  if (typeof val === "string" && val.trim()) return val.trim();
  if (val instanceof Error && val.message.trim()) return val.message.trim();
  if (val && typeof val === "object") {
    const rec = val as { message?: unknown; error?: unknown; detail?: unknown };
    if (typeof rec.message === "string" && rec.message.trim()) return rec.message.trim();
    if (typeof rec.error === "string" && rec.error.trim()) return rec.error.trim();
    if (typeof rec.detail === "string" && rec.detail.trim()) return rec.detail.trim();
    return JSON.stringify(val);
  }
  return "Conversion failed. Please try again.";
}

function parseWavHeader(bytes: Uint8Array): {
  sampleRate: number;
  durationSec: number;
} {
  if (bytes.byteLength < 44) {
    return { sampleRate: 24000, durationSec: 0 };
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const sampleRate = view.getUint32(24, true) || 24000;
  const byteRate = view.getUint32(28, true);
  const dataSize = view.getUint32(40, true);
  if (byteRate > 0 && dataSize > 0) {
    return { sampleRate, durationSec: dataSize / byteRate };
  }
  return { sampleRate, durationSec: 0 };
}

function extractGradioAudioUrl(data: unknown): string | null {
  const first = Array.isArray(data) ? data[0] : data;
  if (typeof first === "string" && first.trim()) return first;
  if (first && typeof first === "object") {
    const rec = first as { url?: unknown; path?: unknown };
    if (typeof rec.url === "string" && rec.url.trim()) return rec.url;
    if (typeof rec.path === "string" && rec.path.trim()) {
      return `https://${HF_SPACE_ID.replace("/", "-")}.hf.space/gradio_api/file=${rec.path}`;
    }
  }
  return null;
}

export const useW2nStore = create<W2nState>((set, get) => ({
  whisperFile: null,
  whisperUrl: null,
  whisperDurationSec: null,

  params: { ...DEFAULT_PARAMS },
  conversionStatus: "idle",
  isConverting: false,
  error: null,

  currentResult: null,
  history: [],

  setWhisperFile: (file, durationSec) => {
    const prevUrl = get().whisperUrl;
    const nextUrl = URL.createObjectURL(file);
    safeRevoke(prevUrl);
    set({
      whisperFile: file,
      whisperUrl: nextUrl,
      whisperDurationSec: durationSec,
      conversionStatus: "idle",
      error: null,
    });
  },

  clearWhisperFile: () => {
    safeRevoke(get().whisperUrl);
    set({
      whisperFile: null,
      whisperUrl: null,
      whisperDurationSec: null,
      conversionStatus: "idle",
      error: null,
    });
  },

  updateParams: (patch) =>
    set((state) => ({
      params: { ...state.params, ...patch },
    })),

  clearError: () => set({ error: null, conversionStatus: "idle" }),

  selectHistoryEntry: (id) => {
    const found = get().history.find((item) => item.id === id);
    if (found) {
      set({ currentResult: found });
    }
  },

  removeHistoryEntry: (id) => {
    const { history, currentResult } = get();
    const target = history.find((item) => item.id === id);
    if (target) {
      safeRevoke(target.whisperUrl);
      safeRevoke(target.outputUrl);
    }
    const nextHistory = history.filter((item) => item.id !== id);
    const nextCurrent =
      currentResult?.id === id ? (nextHistory[0] ?? null) : currentResult;
    set({
      history: nextHistory,
      currentResult: nextCurrent,
    });
  },

  clearHistory: () => {
    for (const item of get().history) {
      safeRevoke(item.whisperUrl);
      safeRevoke(item.outputUrl);
    }
    set({
      history: [],
      currentResult: null,
    });
  },

  convertAudio: async () => {
    const { whisperFile, whisperDurationSec, params, isConverting } = get();
    if (!whisperFile || isConverting) return;

    if (whisperDurationSec !== null && whisperDurationSec > 15) {
      set({
        conversionStatus: "error",
        isConverting: false,
        error: `Audio clip is ${whisperDurationSec.toFixed(1)}s — maximum allowed is 15 seconds.`,
      });
      return;
    }

    const startedAt = Date.now();
    set({
      conversionStatus: "uploading",
      isConverting: true,
      error: null,
    });

    try {
      const client = await Client.connect(HF_SPACE_ID);
      set({ conversionStatus: "queued+converting" });

      const result = await client.predict("/convert", {
        audio: whisperFile,
      });

      const audioUrl = extractGradioAudioUrl(result?.data);
      if (!audioUrl) {
        throw new Error("Space returned no converted audio output.");
      }

      const audioRes = await fetch(audioUrl);
      if (!audioRes.ok) {
        throw new Error(`Failed to fetch converted audio (${audioRes.status}).`);
      }

      const outBuf = await audioRes.arrayBuffer();
      const outBytes = new Uint8Array(outBuf);
      const { sampleRate, durationSec: wavDuration } = parseWavHeader(outBytes);
      const wavBlob = new Blob([outBytes], { type: "audio/wav" });
      const outputUrl = URL.createObjectURL(wavBlob);
      const historyWhisperUrl = URL.createObjectURL(whisperFile);
      const inferenceMs = Date.now() - startedAt;
      const durationSec = wavDuration > 0 ? wavDuration : whisperDurationSec ?? 0;

      const entry: ConversionEntry = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        createdAt: new Date().toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        }),
        whisperName: whisperFile.name,
        whisperUrl: historyWhisperUrl,
        whisperDurationSec,
        outputUrl,
        inferenceMs,
        durationSec,
        sampleRate,
        params: { ...params },
        gradcam: null,
      };

      set((state) => ({
        conversionStatus: "done",
        isConverting: false,
        error: null,
        currentResult: entry,
        history: [entry, ...state.history],
      }));
    } catch (err) {
      set({
        conversionStatus: "error",
        isConverting: false,
        error: normalizeErrorText(err),
      });
    }
  },
}));
