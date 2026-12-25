import { NextRequest, NextResponse } from "next/server";

const MAX_FILE_BYTES = 15 * 1024 * 1024;
const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000/convert";

function formatUpstreamDetail(detail: unknown): string | null {
  if (typeof detail === "string" && detail.trim()) {
    return detail.trim();
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const parts = detail.map((item) => {
      if (typeof item === "string") return item;
      if (item && typeof item === "object") {
        const rec = item as { loc?: unknown; msg?: unknown };
        const loc = Array.isArray(rec.loc) ? rec.loc.join(".") : "";
        const msg = typeof rec.msg === "string" ? rec.msg : JSON.stringify(item);
        return loc ? `${loc}: ${msg}` : msg;
      }
      return String(item);
    });
    const joined = parts.join("; ");
    if (joined.includes("body.ref") && joined.toLowerCase().includes("field required")) {
      return `${joined} — restart the local FastAPI server so it loads the whisper-only backend update.`;
    }
    return joined;
  }
  if (detail && typeof detail === "object") {
    return JSON.stringify(detail);
  }
  return null;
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
  const ref = incoming.get("ref");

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

  const outgoing = new FormData();
  outgoing.append("whisper", whisper, whisper.name || "whisper.wav");

  if (ref instanceof File) {
    if (ref.size === 0) {
      return NextResponse.json(
        { error: "Uploaded reference audio file cannot be empty." },
        { status: 400 }
      );
    }
    if (ref.size > MAX_FILE_BYTES) {
      return NextResponse.json(
        { error: "Reference audio file must be 15 MB or smaller." },
        { status: 413 }
      );
    }
    outgoing.append("ref", ref, ref.name || "ref.wav");
  }

  for (const field of ["w_wh", "w_spk", "steps", "apply_hpf", "seed", "include_gradcam"] as const) {
    const val = incoming.get(field);
    if (val !== null && typeof val === "string") {
      outgoing.append(field, val);
    }
  }

  const backendUrl =
    process.env.W2N_BACKEND_URL?.trim() || DEFAULT_BACKEND_URL;

  const headers: Record<string, string> = {};
  const modalKey = process.env.MODAL_KEY?.trim();
  const modalSecret = process.env.MODAL_SECRET?.trim();
  if (modalKey && modalSecret) {
    headers["Modal-Key"] = modalKey;
    headers["Modal-Secret"] = modalSecret;
  }

  let upstream: Response;
  try {
    upstream = await fetch(backendUrl, {
      method: "POST",
      body: outgoing,
      headers,
    });
  } catch (err) {
    const message =
      err instanceof Error ? err.message : "Failed to connect to inference backend.";
    return NextResponse.json(
      {
        error: `Inference backend unreachable at ${backendUrl}. Start the local FastAPI server (uvicorn backend.server:app --port 8000) and try again.`,
        detail: message,
        backendOffline: true,
      },
      { status: 503 }
    );
  }

  if (!upstream.ok) {
    let errorMessage = `Backend error (${upstream.status})`;
    try {
      const contentType = upstream.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        const json = (await upstream.json()) as {
          detail?: unknown;
          error?: unknown;
        };
        errorMessage =
          formatUpstreamDetail(json.detail) ||
          formatUpstreamDetail(json.error) ||
          errorMessage;
      } else {
        const text = await upstream.text();
        if (text.trim()) errorMessage = text.trim();
      }
    } catch {
      // Keep status fallback
    }
    return NextResponse.json(
      { error: errorMessage, backendOffline: upstream.status === 503 },
      { status: upstream.status }
    );
  }

  const upstreamType = upstream.headers.get("Content-Type") || "";
  if (upstreamType.includes("application/json")) {
    const payload = (await upstream.json()) as Record<string, unknown>;
    return NextResponse.json(payload, { status: 200 });
  }

  const outHeaders = new Headers();
  outHeaders.set("Content-Type", upstreamType || "audio/wav");

  const inferMs = upstream.headers.get("X-Inference-Ms");
  const durSec = upstream.headers.get("X-Duration-Sec");
  const sampleRate = upstream.headers.get("X-Sample-Rate") || "24000";

  if (inferMs) outHeaders.set("X-Inference-Ms", inferMs);
  if (durSec) outHeaders.set("X-Duration-Sec", durSec);
  outHeaders.set("X-Sample-Rate", sampleRate);

  return new NextResponse(upstream.body, {
    status: 200,
    headers: outHeaders,
  });
}
