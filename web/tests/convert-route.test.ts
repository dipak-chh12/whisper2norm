import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";
import { Client } from "@gradio/client";
import { POST } from "@/app/api/convert/route";

function buildRequest(form: FormData): NextRequest {
  return new NextRequest("http://localhost:3000/api/convert", {
    method: "POST",
    body: form,
  });
}

function makeMinimalWavBuffer(durationSec = 0.5, sr = 24000): ArrayBuffer {
  const numSamples = Math.floor(sr * durationSec);
  const dataSize = numSamples * 2;
  const buf = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buf);
  view.setUint32(24, sr, true);
  view.setUint32(28, sr * 2, true);
  view.setUint32(40, dataSize, true);
  return buf;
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
    const res = await POST(buildRequest(new FormData()));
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

  it("passes HF_TOKEN to Client.connect when set and streams 24 kHz WAV back", async () => {
    process.env.HF_TOKEN = "hf_test_token_123";
    process.env.NEXT_PUBLIC_HF_SPACE_ID = "dip999999/whisper2norm";

    const predictMock = vi.fn().mockResolvedValue({
      data: [{ url: "https://dip999999-whisper2norm.hf.space/gradio_api/file=out.wav" }],
    });
    const connectSpy = vi.spyOn(Client, "connect").mockResolvedValue({
      predict: predictMock,
    } as unknown as Client);

    const fetchMock = vi.fn().mockResolvedValue(
      new Response(makeMinimalWavBuffer(1.5, 24000), {
        status: 200,
        headers: { "Content-Type": "audio/wav" },
      })
    );
    vi.stubGlobal("fetch", fetchMock);

    const form = new FormData();
    const wFile = new File([new Uint8Array([1, 2, 3])], "w.wav", { type: "audio/wav" });
    form.append("whisper", wFile);

    const res = await POST(buildRequest(form));
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toBe("audio/wav");
    expect(res.headers.get("X-Sample-Rate")).toBe("24000");
    expect(res.headers.get("X-Duration-Sec")).toBe("1.50");

    expect(connectSpy).toHaveBeenCalledWith("dip999999/whisper2norm", {
      token: "hf_test_token_123",
    });
    expect(predictMock).toHaveBeenCalledWith("/convert", {
      audio: expect.any(File),
    });
  });

  it("returns 400 when Space rejects >15s audio", async () => {
    vi.spyOn(Client, "connect").mockRejectedValue(
      new Error("Audio clip is 16.0s long. Maximum supported length is 15 seconds.")
    );
    const form = new FormData();
    form.append("whisper", new File([new Uint8Array([1, 2])], "w.wav", { type: "audio/wav" }));

    const res = await POST(buildRequest(form));
    expect(res.status).toBe(400);
    const body = (await res.json()) as { error: string };
    expect(body.error).toMatch(/15 seconds/i);
  });
});
