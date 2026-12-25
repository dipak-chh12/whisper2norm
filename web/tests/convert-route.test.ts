import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";
import { POST } from "@/app/api/convert/route";

function buildRequest(form: FormData): NextRequest {
  return new NextRequest("http://localhost:3000/api/convert", {
    method: "POST",
    body: form,
  });
}

describe("POST /api/convert", () => {
  const originalEnv = { ...process.env };

  beforeEach(() => {
    vi.restoreAllMocks();
    process.env = { ...originalEnv };
  });

  afterEach(() => {
    process.env = originalEnv;
  });

  it("returns 400 when whisper file is missing", async () => {
    const form = new FormData();
    const res = await POST(buildRequest(form));
    expect(res.status).toBe(400);
    const body = (await res.json()) as { error: string };
    expect(body.error).toMatch(/required/i);
  });

  it("returns 400 when whisper file is empty", async () => {
    const form = new FormData();
    form.append("whisper", new File([], "empty.wav", { type: "audio/wav" }));

    const res = await POST(buildRequest(form));
    expect(res.status).toBe(400);
  });

  it("returns 413 when whisper file exceeds 15 MB", async () => {
    const big = new Uint8Array(15 * 1024 * 1024 + 1);
    const form = new FormData();
    form.append("whisper", new File([big], "big.wav", { type: "audio/wav" }));

    const res = await POST(buildRequest(form));
    expect(res.status).toBe(413);
  });

  it("returns 503 with backendOffline=true when backend is unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("ECONNREFUSED")));

    const form = new FormData();
    form.append("whisper", new File([new Uint8Array([1, 2, 3])], "w.wav", { type: "audio/wav" }));

    const res = await POST(buildRequest(form));
    expect(res.status).toBe(503);
    const body = (await res.json()) as { backendOffline?: boolean };
    expect(body.backendOffline).toBe(true);
  });

  it("forwards whisper-only audio and Modal headers when configured, and streams WAV back", async () => {
    process.env.W2N_BACKEND_URL = "https://example.modal.run/convert";
    process.env.MODAL_KEY = "mk_test";
    process.env.MODAL_SECRET = "ms_test";

    const fakeWav = new Uint8Array([82, 73, 70, 70]);
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(fakeWav, {
        status: 200,
        headers: {
          "Content-Type": "audio/wav",
          "X-Inference-Ms": "412",
          "X-Duration-Sec": "2.50",
          "X-Sample-Rate": "24000",
        },
      })
    );
    vi.stubGlobal("fetch", fetchMock);

    const form = new FormData();
    form.append("whisper", new File([new Uint8Array([1, 2, 3])], "w.wav", { type: "audio/wav" }));
    form.append("w_wh", "1.7");
    form.append("steps", "32");

    const res = await POST(buildRequest(form));
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toBe("audio/wav");
    expect(res.headers.get("X-Inference-Ms")).toBe("412");
    expect(res.headers.get("X-Duration-Sec")).toBe("2.50");
    expect(res.headers.get("X-Sample-Rate")).toBe("24000");

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [calledUrl, calledInit] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(calledUrl).toBe("https://example.modal.run/convert");
    expect((calledInit.headers as Record<string, string>)["Modal-Key"]).toBe("mk_test");
    expect((calledInit.headers as Record<string, string>)["Modal-Secret"]).toBe("ms_test");
  });

  it("formats FastAPI 422 validation detail arrays as a readable string", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            detail: [
              {
                type: "missing",
                loc: ["body", "ref"],
                msg: "Field required",
                input: null,
              },
            ],
          }),
          { status: 422, headers: { "Content-Type": "application/json" } }
        )
      )
    );

    const form = new FormData();
    form.append("whisper", new File([new Uint8Array([1, 2, 3])], "w.wav", { type: "audio/wav" }));

    const res = await POST(buildRequest(form));
    expect(res.status).toBe(422);
    const body = (await res.json()) as { error: unknown };
    expect(typeof body.error).toBe("string");
    expect(body.error).toContain("body.ref: Field required");
    expect(body.error).toContain("restart the local FastAPI server");
  });

  it("forwards JSON response cleanly when include_gradcam=true", async () => {
    const mockJson = {
      audio_base64: "UklGRg==",
      sample_rate: 24000,
      duration_sec: 1.5,
      inference_ms: 420,
      gradcam: {
        layer: "mid_res1",
        freq_bins: 2,
        time_bins: 2,
        heatmap: [
          [0.1, 0.8],
          [0.2, 0.9],
        ],
        mel: [
          [0.3, 0.7],
          [0.4, 0.6],
        ],
        temporal: [0.15, 0.85],
      },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(mockJson), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
    );

    const form = new FormData();
    form.append("whisper", new File([new Uint8Array([1, 2, 3])], "w.wav", { type: "audio/wav" }));
    form.append("include_gradcam", "true");

    const res = await POST(buildRequest(form));
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toContain("application/json");
    const data = (await res.json()) as typeof mockJson;
    expect(data.gradcam.layer).toBe("mid_res1");
    expect(data.audio_base64).toBe("UklGRg==");
  });
});
