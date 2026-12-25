import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Client } from "@gradio/client";
import { HF_SPACE_ID, useW2nStore } from "@/store/useW2nStore";

function makeMinimalWavBytes(durationSec = 0.5, sr = 24000): ArrayBuffer {
  const numSamples = Math.floor(sr * durationSec);
  const dataSize = numSamples * 2;
  const buf = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buf);
  view.setUint32(24, sr, true);
  view.setUint32(28, sr * 2, true);
  view.setUint32(40, dataSize, true);
  return buf;
}

describe("useW2nStore", () => {
  let urlSeq = 0;
  let createSpy: ReturnType<typeof vi.spyOn>;
  let revokeSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    urlSeq = 0;
    useW2nStore.getState().clearWhisperFile();
    useW2nStore.getState().clearHistory();
    useW2nStore.getState().clearError();

    createSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockImplementation(() => `blob:mock-${++urlSeq}`);
    revokeSpy = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("revokes previous object URLs when files are replaced or cleared", () => {
    const f1 = new File([new Uint8Array([1])], "w1.wav", { type: "audio/wav" });
    const f2 = new File([new Uint8Array([2])], "w2.wav", { type: "audio/wav" });

    useW2nStore.getState().setWhisperFile(f1, 1.5);
    expect(useW2nStore.getState().whisperUrl).toBe("blob:mock-1");

    useW2nStore.getState().setWhisperFile(f2, 2.0);
    expect(revokeSpy).toHaveBeenCalledWith("blob:mock-1");
    expect(useW2nStore.getState().whisperUrl).toBe("blob:mock-2");

    useW2nStore.getState().clearWhisperFile();
    expect(revokeSpy).toHaveBeenCalledWith("blob:mock-2");
    expect(useW2nStore.getState().whisperFile).toBeNull();
  });

  it("rejects clips over 15 seconds client-side", async () => {
    const wFile = new File([new Uint8Array([1])], "long.wav", { type: "audio/wav" });
    useW2nStore.getState().setWhisperFile(wFile, 16.2);

    await useW2nStore.getState().convertAudio();
    const state = useW2nStore.getState();
    expect(state.conversionStatus).toBe("error");
    expect(state.error).toMatch(/15 seconds/i);
  });

  it("connects to HF Space via @gradio/client, saves output, and revokes on removal", async () => {
    const wFile = new File([new Uint8Array([1, 2])], "whisper.wav", { type: "audio/wav" });
    useW2nStore.getState().setWhisperFile(wFile, 1.2);

    const predictMock = vi.fn().mockResolvedValue({
      data: [{ url: "https://dip999999-whisper2norm.hf.space/file=out.wav" }],
    });
    const connectSpy = vi.spyOn(Client, "connect").mockResolvedValue({
      predict: predictMock,
    } as unknown as Client);

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(makeMinimalWavBytes(1.25, 24000), {
          status: 200,
          headers: { "Content-Type": "audio/wav" },
        })
      )
    );

    await useW2nStore.getState().convertAudio();

    expect(connectSpy).toHaveBeenCalledWith(HF_SPACE_ID);
    expect(predictMock).toHaveBeenCalledWith("/convert", { audio: wFile });

    const state = useW2nStore.getState();
    expect(state.conversionStatus).toBe("done");
    expect(state.isConverting).toBe(false);
    expect(state.error).toBeNull();
    expect(state.history.length).toBe(1);
    expect(state.currentResult?.sampleRate).toBe(24000);
    expect(state.currentResult?.durationSec).toBeCloseTo(1.25, 2);
    expect(createSpy).toHaveBeenCalled();

    const entryId = state.history[0].id;
    const entryWhisperUrl = state.history[0].whisperUrl;
    const entryOutputUrl = state.history[0].outputUrl;

    useW2nStore.getState().removeHistoryEntry(entryId);
    expect(revokeSpy).toHaveBeenCalledWith(entryWhisperUrl);
    expect(revokeSpy).toHaveBeenCalledWith(entryOutputUrl);
    expect(useW2nStore.getState().history.length).toBe(0);
    expect(useW2nStore.getState().currentResult).toBeNull();
  });

  it("sets conversionStatus='error' with string message when Space fails", async () => {
    const wFile = new File([new Uint8Array([1])], "whisper.wav", { type: "audio/wav" });
    useW2nStore.getState().setWhisperFile(wFile, 1.0);

    vi.spyOn(Client, "connect").mockRejectedValue(new Error("Space is sleeping"));

    await useW2nStore.getState().convertAudio();
    const state = useW2nStore.getState();
    expect(state.conversionStatus).toBe("error");
    expect(state.isConverting).toBe(false);
    expect(state.error).toBe("Space is sleeping");
  });
});
