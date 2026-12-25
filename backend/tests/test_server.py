import io
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend import server


def _make_wav_bytes(
    freq: float = 440.0,
    sr: int = 16000,
    duration_sec: float = 0.5,
    channels: int = 1,
    amp: float = 0.4,
) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    mono = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    data = np.column_stack([mono] * channels) if channels > 1 else mono
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_resolve_model_paths_finds_existing_kaggle_files():
    ckpt_path, flow_unet_path = server._resolve_model_paths()
    assert ckpt_path.is_file()
    assert ckpt_path.name == "best.pt"
    assert flow_unet_path.is_file()
    assert flow_unet_path.name == "flow_unet.py"


def test_flow_unet_forward_and_padding():
    ckpt_path, flow_unet_path = server._resolve_model_paths()
    FlowUNet = server._load_flow_unet_class(flow_unet_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = FlowUNet(**ckpt["model_cfg"]).eval()
    model.load_state_dict(ckpt["ema"])

    # Use T=37 (non-multiple of 8) to exercise internal time & mel padding
    b, t_mel = 3, 37
    x = torch.randn(b, 100, t_mel)
    t = torch.tensor([0.0, 0.5, 0.9])
    wh = torch.randn(b, 512, t_mel)
    spk = torch.randn(b, 192)
    drop_w = torch.tensor([True, False, False])
    drop_s = torch.tensor([True, True, False])

    with torch.inference_mode():
        out = model(x, t, wh, spk, mask=None, drop_w=drop_w, drop_s=drop_s)

    assert out.shape == (b, 100, t_mel)
    assert torch.isfinite(out).all()


def test_format_mel_stat_shapes():
    scalar = server._format_mel_stat(-1.25, torch.device("cpu"))
    assert isinstance(scalar, float) and scalar == -1.25

    t1d = server._format_mel_stat(torch.ones(100), torch.device("cpu"))
    assert isinstance(t1d, torch.Tensor)
    assert t1d.shape == (1, 100, 1)


def test_preprocess_whisper_hpf_and_norm():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    low_freq = 0.5 * np.sin(2 * np.pi * 40.0 * t)
    high_freq = 0.2 * np.sin(2 * np.pi * 1000.0 * t)
    sig = (low_freq + high_freq).astype(np.float32)

    out_hpf = server._preprocess_whisper(sig, apply_hpf=True)
    out_nohpf = server._preprocess_whisper(sig, apply_hpf=False)

    assert np.isclose(np.max(np.abs(out_hpf)), 0.8, atol=1e-4)
    assert np.isclose(np.max(np.abs(out_nohpf)), 0.8, atol=1e-4)
    # 40 Hz component should be strongly attenuated relative to 1 kHz when HPF is on
    fft_hpf = np.abs(np.fft.rfft(out_hpf))
    fft_nohpf = np.abs(np.fft.rfft(out_nohpf))
    assert fft_hpf[40] < fft_nohpf[40] * 0.1


def test_preprocess_ref_norm():
    sig = np.array([0.0, 0.25, -0.5, 0.1], dtype=np.float32)
    out = server._preprocess_ref(sig)
    assert np.isclose(np.max(np.abs(out)), 0.9, atol=1e-5)


def test_decode_audio_resamples_stereo_24k_to_mono_16k():
    raw = _make_wav_bytes(freq=440.0, sr=24000, duration_sec=0.5, channels=2)
    wav = server._decode_audio_to_16k_mono(raw, "clip.wav")
    assert wav.ndim == 1
    assert wav.dtype == np.float32
    assert abs(len(wav) - 8000) <= 32


def test_decode_audio_rejects_too_short():
    raw = _make_wav_bytes(freq=440.0, sr=16000, duration_sec=0.05, channels=1)
    with pytest.raises(HTTPException) as exc:
        server._decode_audio_to_16k_mono(raw, "short.wav")
    assert exc.value.status_code == 400


def test_health_endpoint_states():
    server.STATE.clear()
    client = TestClient(server.app)
    res_empty = client.get("/health")
    assert res_empty.status_code == 503

    server.STATE.update({"device": torch.device("cpu"), "epoch": 26, "val_loss": 0.275296})
    res_ok = client.get("/health")
    assert res_ok.status_code == 200
    assert res_ok.json() == {
        "status": "ok",
        "device": "cpu",
        "epoch": 26,
        "val_loss": 0.275296,
    }
    server.STATE.clear()


class _DummyWhisperFE:
    def __call__(self, wav, sampling_rate=16000, return_tensors="pt"):
        class _Out:
            input_features = torch.zeros((1, 80, 3000), dtype=torch.float32)

        return _Out()


class _DummyWhisperEncoder:
    def __call__(self, input_features):
        class _Out:
            last_hidden_state = torch.zeros((1, 1500, 512), dtype=torch.float32)

        return _Out()


class _DummySpkEnc:
    def encode_batch(self, wav_tensor):
        return torch.ones((1, 1, 192), dtype=torch.float32)


class _DummyVocos:
    def decode(self, mel):
        t_mel = mel.shape[-1]
        return torch.zeros((1, t_mel * 256), dtype=torch.float32)


def test_convert_endpoint_validation_and_inference(monkeypatch):
    ckpt_path, flow_unet_path = server._resolve_model_paths()
    FlowUNet = server._load_flow_unet_class(flow_unet_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    flow_model = FlowUNet(**ckpt["model_cfg"]).eval()
    flow_model.load_state_dict(ckpt["ema"])

    server.STATE.clear()
    server.STATE.update(
        {
            "device": torch.device("cpu"),
            "spk_device": torch.device("cpu"),
            "vocos_device": torch.device("cpu"),
            "ckpt_path": str(ckpt_path),
            "epoch": 26,
            "val_loss": float(ckpt["val_loss"]),
            "flow_model": flow_model,
            "mel_mean": server._format_mel_stat(ckpt["mel_stats"]["mean"], torch.device("cpu")),
            "mel_std": server._format_mel_stat(ckpt["mel_stats"]["std"], torch.device("cpu")),
            "w_fe": _DummyWhisperFE(),
            "w_enc": _DummyWhisperEncoder(),
            "spk_enc": _DummySpkEnc(),
            "vocos": _DummyVocos(),
        }
    )

    try:
        client = TestClient(server.app)

        # Empty file rejected with 400
        res_empty = client.post(
            "/convert",
            files={
                "whisper": ("w.wav", b"", "audio/wav"),
                "ref": ("r.wav", _make_wav_bytes(), "audio/wav"),
            },
        )
        assert res_empty.status_code == 400

        # Oversized file rejected with 413
        oversized = b"0" * (server.MAX_FILE_BYTES + 1)
        res_big = client.post(
            "/convert",
            files={
                "whisper": ("w.wav", oversized, "audio/wav"),
            },
        )
        assert res_big.status_code == 413

        # Whisper-only conversion (no reference audio) returns 24 kHz WAV
        w_bytes = _make_wav_bytes(freq=300.0, sr=16000, duration_sec=0.4)
        res_whisper_only = client.post(
            "/convert",
            files={
                "whisper": ("w.wav", w_bytes, "audio/wav"),
            },
            data={"w_wh": "1.5", "steps": "4", "apply_hpf": "true", "seed": "42"},
        )
        assert res_whisper_only.status_code == 200
        assert res_whisper_only.headers["content-type"] == "audio/wav"
        assert res_whisper_only.headers["x-sample-rate"] == "24000"
        assert int(res_whisper_only.headers["x-inference-ms"]) >= 0
        assert float(res_whisper_only.headers["x-duration-sec"]) > 0.0

        wav_wo, sr_wo = sf.read(io.BytesIO(res_whisper_only.content), dtype="float32")
        assert sr_wo == 24000
        assert wav_wo.ndim == 1
        assert len(wav_wo) > 0

        # Optional reference audio conversion also works (3-branch CFG)
        r_bytes = _make_wav_bytes(freq=220.0, sr=16000, duration_sec=0.4)
        res_ok = client.post(
            "/convert",
            files={
                "whisper": ("w.wav", w_bytes, "audio/wav"),
                "ref": ("r.wav", r_bytes, "audio/wav"),
            },
            data={"w_wh": "1.5", "w_spk": "2.0", "steps": "4", "apply_hpf": "true", "seed": "42"},
        )
        assert res_ok.status_code == 200
        wav_out, sr_out = sf.read(io.BytesIO(res_ok.content), dtype="float32")
        assert sr_out == 24000
        assert wav_out.ndim == 1
        assert len(wav_out) > 0

        # Grad-CAM payload returns base64 WAV + mid_res1 heatmap, mel, and temporal curve
        res_cam = client.post(
            "/convert",
            files={"whisper": ("w.wav", w_bytes, "audio/wav")},
            data={
                "w_wh": "1.5",
                "steps": "4",
                "apply_hpf": "true",
                "seed": "42",
                "include_gradcam": "true",
            },
        )
        assert res_cam.status_code == 200
        payload = res_cam.json()
        assert payload["sample_rate"] == 24000
        assert payload["duration_sec"] > 0
        assert isinstance(payload["audio_base64"], str) and len(payload["audio_base64"]) > 20
        cam = payload["gradcam"]
        assert cam["layer"] == "mid_res1"
        assert cam["freq_bins"] == 50
        assert cam["time_bins"] >= 16
        assert len(cam["heatmap"]) == cam["freq_bins"]
        assert len(cam["heatmap"][0]) == cam["time_bins"]
        assert len(cam["mel"]) == cam["freq_bins"]
        assert len(cam["temporal"]) == cam["time_bins"]
    finally:
        server.STATE.clear()
