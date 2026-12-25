import { NextRequest, NextResponse } from "next/server";
import { Client } from "@gradio/client";

const MAX_FILE_BYTES = 15 * 1024 * 1024;
const DEFAULT_SPACE_ID = "dip999999/whisper2norm";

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

function extractGradioAudioUrl(data: unknown, spaceId: string): string | null {
  const first = Array.isArray(data) ? data[0] : data;
  if (typeof first === "string" && first.trim()) return first;
  if (first && typeof first === "object") {
    const rec = first as { url?: unknown; path?: unknown };
    if (typeof rec.url === "string" && rec.url.trim()) return rec.url;
    if (typeof rec.path === "string" && rec.path.trim()) {
      return `https://${spaceId.replace("/", "-")}.hf.space/gradio_api/file=${rec.path}`;
    }
  }
  return null;
}

function normalizeError(err: unknown): string {
  if (typeof err === "string" && err.trim()) return err.trim();
  if (err instanceof Error && err.message.trim()) return err.message.trim();
  if (err && typeof err === "object") {
    const rec = err as { message?: unknown; error?: unknown; detail?: unknown };
    if (typeof rec.message === "string" && rec.message.trim()) return rec.message.trim();
    if (typeof rec.error === "string" && rec.error.trim()) return rec.error.trim();
    if (typeof rec.detail === "string" && rec.detail.trim()) return rec.detail.trim();
    return JSON.stringify(err);
  }
  return "Space conversion failed. Please try again.";
}

export async function POST(req: NextRequest) {
  let incoming: FormData;
  try {
    incoming = await req.formData();
  } catch {
    return NextResponse.json(
      { error: "Invalid multipart form request." },
      { status: 400 }
    );
  }

  const whisper = incoming.get("whisper");
  if (!(whisper instanceof File)) {
    return NextResponse.json(
      { error: "Whisper audio file is required." },
      { status: 400 }
    );
  }
  if (whisper.size === 0) {
    return NextResponse.json(
      { error: "Uploaded whisper audio file cannot be empty." },
      { status: 400 }
    );
  }
  if (whisper.size > MAX_FILE_BYTES) {
    return NextResponse.json(
      { error: "Whisper audio file must be 15 MB or smaller." },
      { status: 413 }
    );
  }

  const spaceId =
    process.env.NEXT_PUBLIC_HF_SPACE_ID?.trim() || DEFAULT_SPACE_ID;
  const rawToken = process.env.HF_TOKEN?.trim();
  const hfToken =
    rawToken && rawToken.startsWith("hf_")
      ? (rawToken as `hf_${string}`)
      : undefined;

  const t0 = Date.now();
  try {
    const client = await Client.connect(
      spaceId,
      hfToken ? { token: hfToken } : undefined
    );
    const result = await client.predict("/convert", {
      audio: whisper,
    });

    const audioUrl = extractGradioAudioUrl(result?.data, spaceId);
    if (!audioUrl) {
      return NextResponse.json(
        { error: "Space returned no converted audio output." },
        { status: 502 }
      );
    }

    const audioRes = await fetch(
      audioUrl,
      hfToken ? { headers: { Authorization: `Bearer ${hfToken}` } } : undefined
    );
    if (!audioRes.ok) {
      return NextResponse.json(
        { error: `Failed to download converted audio (${audioRes.status}).` },
        { status: 502 }
      );
    }

    const outBuf = await audioRes.arrayBuffer();
    const outBytes = new Uint8Array(outBuf);
    const { sampleRate, durationSec } = parseWavHeader(outBytes);
    const inferMs = Date.now() - t0;

    return new NextResponse(outBytes, {
      status: 200,
      headers: {
        "Content-Type": "audio/wav",
        "X-Inference-Ms": String(inferMs),
        "X-Duration-Sec": durationSec.toFixed(2),
        "X-Sample-Rate": String(sampleRate),
      },
    });
  } catch (err) {
    const msg = normalizeError(err);
    const status = msg.toLowerCase().includes("15 seconds") ? 400 : 502;
    return NextResponse.json({ error: msg }, { status });
  }
}
