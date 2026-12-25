from contextlib import asynccontextmanager
import base64
import importlib.util
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import WhisperFeatureExtractor, WhisperModel
from vocos import Vocos

try:
    from speechbrain.inference.speaker import EncoderClassifier
except ImportError:
    from speechbrain.pretrained import EncoderClassifier


MAX_FILE_BYTES = 15 * 1024 * 1024
WHISPER_SR = 16000
TARGET_SR = 24000
MAX_AUDIO_SEC = 30
MIN_SAMPLES = 1600

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_model_paths() -> tuple[Path, Path]:
    env_ckpt = os.environ.get("W2N_CKPT_PATH", "").strip()
    env_model_dir = os.environ.get("W2N_MODEL_DIR", "").strip()

    ckpt_candidates = [
        Path(env_ckpt) if env_ckpt else None,
        REPO_ROOT / "vctk_w2n_ckpts" / "results" / "vctk_w2n_ckpts" / "flow_full" / "best.pt",
        REPO_ROOT / "vctk_w2n_ckpts" / "results" / "best.pt",
        REPO_ROOT / "results" / "best.pt",
        REPO_ROOT / "result" / "best.pt",
    ]
    ckpt_path = next((p for p in ckpt_candidates if p and p.is_file()), None)
    if ckpt_path is None:
        for base in [REPO_ROOT / "vctk_w2n_ckpts", REPO_ROOT / "results", REPO_ROOT / "result"]:
            if base.is_dir():
                found = sorted(base.rglob("best.pt"))
                if found:
                    ckpt_path = found[0]
                    break
    if ckpt_path is None:
        raise FileNotFoundError(
            "Could not locate best.pt. Set W2N_CKPT_PATH to the checkpoint path."
        )

    model_candidates = [
        Path(env_model_dir) / "flow_unet.py" if env_model_dir else None,
        ckpt_path.parent / "flow_unet.py",
        REPO_ROOT / "vctk_w2n_ckpts" / "results" / "flow_unet.py",
        REPO_ROOT / "results" / "flow_unet.py",
        REPO_ROOT / "result" / "flow_unet.py",
    ]
    flow_unet_path = next((p for p in model_candidates if p and p.is_file()), None)
    if flow_unet_path is None:
        for base in [REPO_ROOT / "vctk_w2n_ckpts", REPO_ROOT / "results", REPO_ROOT / "result"]:
            if base.is_dir():
                found = sorted(base.rglob("flow_unet.py"))
                if found:
                    flow_unet_path = found[0]
                    break
    if flow_unet_path is None:
        raise FileNotFoundError(
            "Could not locate flow_unet.py. Set W2N_MODEL_DIR to the directory containing flow_unet.py."
        )

    return ckpt_path, flow_unet_path


def _load_flow_unet_class(flow_unet_path: Path):
    spec = importlib.util.spec_from_file_location("flow_unet", str(flow_unet_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {flow_unet_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FlowUNet


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _format_mel_stat(val: Any, device: torch.device) -> torch.Tensor | float:
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=torch.float32)
        if t.ndim == 1:
            return t.view(1, -1, 1)
        if t.ndim == 2:
            return t.unsqueeze(0)
        return t
    return float(val)


def _decode_audio_to_16k_mono(raw_bytes: bytes, filename: str | None) -> np.ndarray:
    if shutil.which("ffmpeg") is None:
        raise HTTPException(
            status_code=500,
            detail="ffmpeg is not installed on PATH. Install via `brew install ffmpeg`.",
        )

    suffix = Path(filename or "input.wav").suffix.lower()
    if not suffix or len(suffix) > 10:
        suffix = ".bin"

    in_path: str | None = None
    out_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f_in:
            f_in.write(raw_bytes)
            in_path = f_in.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f_out:
            out_path = f_out.name

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            in_path,
            "-ac",
            "1",
            "-ar",
            str(WHISPER_SR),
            "-f",
            "wav",
            out_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            err_msg = proc.stderr.strip() or "ffmpeg failed to decode audio"
            raise HTTPException(status_code=400, detail=f"Invalid audio file: {err_msg}")

        wav, sr = sf.read(out_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != WHISPER_SR:
            raise HTTPException(status_code=400, detail=f"Unexpected decoded sample rate: {sr}")

        wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        max_samples = MAX_AUDIO_SEC * WHISPER_SR
        if len(wav) > max_samples:
            wav = wav[:max_samples]
        if len(wav) < MIN_SAMPLES:
            raise HTTPException(
                status_code=400,
                detail="Audio clip is too short (minimum 0.1 seconds / 1600 samples at 16 kHz).",
            )
        return wav
    finally:
        for p in (in_path, out_path):
            if p and os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


def _preprocess_whisper(w16: np.ndarray, apply_hpf: bool) -> np.ndarray:
    out = w16.astype(np.float32, copy=True)
    if apply_hpf:
        sos = butter(4, 200.0, btype="highpass", fs=WHISPER_SR, output="sos")
        out = sosfilt(sos, out).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = (out / peak) * 0.8
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _preprocess_ref(r16: np.ndarray) -> np.ndarray:
    out = r16.astype(np.float32, copy=True)
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = (out / peak) * 0.9
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _compute_gradcam_payload(
    flow_model: Any,
    x_mid: torch.Tensor,
    wh_al: torch.Tensor,
    mel_pred: torch.Tensor,
    spk_emb: torch.Tensor | None,
    t_mid: float,
    device: torch.device,
) -> dict[str, Any]:
    """Compute Grad-CAM on FlowUNet.mid_res1 at the midpoint ODE step."""
    acts: dict[str, torch.Tensor] = {}

    def _fwd_hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
        out.retain_grad()
        acts["val"] = out

    target_layer = flow_model.mid_res1
    hook = target_layer.register_forward_hook(_fwd_hook)
    try:
        flow_model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x_in = x_mid.detach().clone().requires_grad_(True)
            wh_in = wh_al.detach().clone()
            t_in = torch.tensor([t_mid], device=device, dtype=torch.float32)
            if spk_emb is not None:
                spk_in = spk_emb.detach().clone()
                drop_s = torch.tensor([False], device=device)
            else:
                spk_in = torch.zeros(
                    (1, flow_model.null_spk.shape[-1]),
                    device=device,
                    dtype=torch.float32,
                )
                drop_s = torch.tensor([True], device=device)
            drop_w = torch.tensor([False], device=device)

            v_pred = flow_model(
                x_in,
                t_in,
                wh_in,
                spk_in,
                mask=None,
                drop_w=drop_w,
                drop_s=drop_s,
            )
            score = (v_pred[:, : flow_model.n_mels, :] ** 2).mean()
            score.backward()

        act = acts["val"].detach()[0].float().cpu()
        grad = acts["val"].grad.detach()[0].float().cpu()
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0))
    finally:
        hook.remove()
        flow_model.zero_grad(set_to_none=True)

    t_mel = mel_pred.shape[-1]
    freq_bins = 50
    time_bins = min(160, max(16, t_mel))

    cam_up = F.interpolate(
        cam[None, None],
        size=(freq_bins, time_bins),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    c_min = float(cam_up.min())
    c_max = float(cam_up.max())
    cam_norm = (cam_up - c_min) / max(c_max - c_min, 1e-8)

    mel_cpu = mel_pred[0].detach().float().cpu()
    mel_up = F.interpolate(
        mel_cpu[None, None],
        size=(freq_bins, time_bins),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    m_low = float(torch.quantile(mel_up, 0.02))
    m_high = float(torch.quantile(mel_up, 0.99))
    mel_norm = ((mel_up - m_low) / max(m_high - m_low, 1e-6)).clamp(0.0, 1.0)

    temporal = cam_norm.mean(dim=0)
    t_min = float(temporal.min())
    t_max = float(temporal.max())
    temporal_norm = (temporal - t_min) / max(t_max - t_min, 1e-8)

    return {
        "layer": "mid_res1",
        "freq_bins": freq_bins,
        "time_bins": time_bins,
        "heatmap": np.round(cam_norm.numpy(), 3).tolist(),
        "mel": np.round(mel_norm.numpy(), 3).tolist(),
        "temporal": np.round(temporal_norm.numpy(), 3).tolist(),
    }


STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = _select_device()
    ckpt_path, flow_unet_path = _resolve_model_paths()
    FlowUNet = _load_flow_unet_class(flow_unet_path)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = ckpt["model_cfg"]
    state_dict = ckpt.get("ema") or ckpt.get("model")
    if state_dict is None:
        raise KeyError("Checkpoint contains neither 'ema' nor 'model' weights.")

    flow_model = FlowUNet(**model_cfg).to(device).eval()
    flow_model.load_state_dict(state_dict)

    mel_stats_raw = ckpt["mel_stats"]
    mel_mean = _format_mel_stat(mel_stats_raw["mean"], device)
    mel_std = _format_mel_stat(mel_stats_raw["std"], device)

    whisper_id = "openai/whisper-base"
    w_fe = WhisperFeatureExtractor.from_pretrained(whisper_id)
    w_full = WhisperModel.from_pretrained(whisper_id)
    w_enc = w_full.get_encoder().to(device).eval()
    del w_full

    # Speaker encoder is optional (loaded lazily only if a reference clip is passed)
    spk_device = torch.device("cpu") if device.type == "mps" else device

    # Vocos ISTFT uses complex tensors which can fail on MPS; keep Vocos on CPU when on MPS
    vocos_device = torch.device("cpu") if device.type == "mps" else device
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(vocos_device).eval()

    raw_epoch = ckpt.get("epoch")
    epoch_num = int(raw_epoch) + 1 if raw_epoch is not None else None
    raw_val_loss = ckpt.get("val_loss")
    val_loss = float(raw_val_loss) if raw_val_loss is not None else None

    STATE.update(
        {
            "device": device,
            "spk_device": spk_device,
            "vocos_device": vocos_device,
            "ckpt_path": str(ckpt_path),
            "epoch": epoch_num,
            "val_loss": val_loss,
            "flow_model": flow_model,
            "mel_mean": mel_mean,
            "mel_std": mel_std,
            "w_fe": w_fe,
            "w_enc": w_enc,
            "spk_enc": None,
            "vocos": vocos,
        }
    )
    yield
    STATE.clear()


app = FastAPI(title="whisper2normal Local Inference Bridge", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Inference-Ms", "X-Duration-Sec", "X-Sample-Rate"],
)


@app.get("/health")
async def health():
    if not STATE:
        raise HTTPException(status_code=503, detail="Models are still loading.")
    return {
        "status": "ok",
        "device": str(STATE["device"]),
        "epoch": STATE["epoch"],
        "val_loss": STATE["val_loss"],
    }


@app.post("/convert")
async def convert(
    whisper: UploadFile = File(...),
    ref: UploadFile | None = File(None),
    w_wh: float = Form(1.5),
    w_spk: float = Form(2.0),
    steps: int = Form(32),
    apply_hpf: bool = Form(True),
    seed: int = Form(42),
    include_gradcam: bool = Form(False),
):
    if not STATE:
        raise HTTPException(status_code=503, detail="Models are not initialized.")

    if not whisper.filename:
        raise HTTPException(status_code=400, detail="Whisper audio file is required.")

    wh_bytes = await whisper.read()
    if len(wh_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded whisper audio file must not be empty.")
    if len(wh_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Whisper audio file must be 15 MB or smaller.")

    has_ref = ref is not None and bool(ref.filename)
    ref_bytes = b""
    if has_ref and ref is not None:
        ref_bytes = await ref.read()
        if len(ref_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded reference audio file must not be empty.")
        if len(ref_bytes) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail="Reference audio file must be 15 MB or smaller.")

    steps = max(4, min(100, int(steps)))
    w_wh = float(np.clip(w_wh, 0.0, 5.0))
    w_spk = float(np.clip(w_spk, 0.0, 5.0))
    seed = int(seed)

    w16_raw = _decode_audio_to_16k_mono(wh_bytes, whisper.filename)
    w16 = _preprocess_whisper(w16_raw, apply_hpf=apply_hpf)

    r16: np.ndarray | None = None
    if has_ref and ref is not None:
        r16_raw = _decode_audio_to_16k_mono(ref_bytes, ref.filename)
        r16 = _preprocess_ref(r16_raw)

    device: torch.device = STATE["device"]
    spk_device: torch.device = STATE["spk_device"]
    vocos_device: torch.device = STATE["vocos_device"]
    w_fe: WhisperFeatureExtractor = STATE["w_fe"]
    w_enc = STATE["w_enc"]
    flow_model = STATE["flow_model"]
    vocos: Vocos = STATE["vocos"]
    mel_mean = STATE["mel_mean"]
    mel_std = STATE["mel_std"]

    t0 = time.perf_counter()

    with torch.inference_mode():
        inp = w_fe(w16, sampling_rate=WHISPER_SR, return_tensors="pt").input_features.to(device)
        n_wh = max(1, min(1500, math.ceil(len(w16) / 320.0)))
        wh = w_enc(input_features=inp).last_hidden_state[0, :n_wh, :].float()

        t_mel = max(8, int(len(w16) * (TARGET_SR / WHISPER_SR)) // 256 + 1)
        wh_al = F.interpolate(
            wh.transpose(0, 1).unsqueeze(0),
            size=t_mel,
            mode="linear",
            align_corners=False,
        )

        # Generate initial noise on CPU generator and move to target device to avoid MPS generator issues
        gen = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn((1, 100, t_mel), generator=gen, dtype=torch.float32).to(device)

        dt = 1.0 / steps
        mid_idx = steps // 2
        t_mid = mid_idx * dt
        x_mid = x.clone()
        spk_emb_used: torch.Tensor | None = None

        if r16 is not None:
            spk_enc = STATE.get("spk_enc")
            if spk_enc is None:
                spk_enc = EncoderClassifier.from_hparams(
                    source="speechbrain/spkrec-ecapa-voxceleb",
                    run_opts={"device": str(spk_device)},
                )
                spk_enc.eval()
                STATE["spk_enc"] = spk_enc

            ref_t = torch.from_numpy(r16).unsqueeze(0).to(spk_device)
            spk_raw = spk_enc.encode_batch(ref_t).reshape(-1).float()
            spk_emb = F.normalize(spk_raw, dim=0).unsqueeze(0).to(device)
            spk_emb_used = spk_emb

            wh_3 = wh_al.expand(3, -1, -1)
            spk_3 = spk_emb.expand(3, -1)
            drop_w = torch.tensor([True, False, False], device=device)
            drop_s = torch.tensor([True, True, False], device=device)

            for i in range(steps):
                if i == mid_idx:
                    x_mid = x.clone()
                t_3 = torch.full((3,), i * dt, device=device, dtype=torch.float32)
                v_out = flow_model(
                    x.expand(3, -1, -1),
                    t_3,
                    wh_3,
                    spk_3,
                    mask=None,
                    drop_w=drop_w,
                    drop_s=drop_s,
                )
                v_u, v_w, v_f = v_out[0:1], v_out[1:2], v_out[2:3]
                x = x + dt * (v_u + w_wh * (v_w - v_u) + w_spk * (v_f - v_w))
        else:
            # Whisper-only 2-branch CFG using the model's learned unconditional null_spk
            wh_2 = wh_al.expand(2, -1, -1)
            spk_2 = torch.zeros((2, flow_model.null_spk.shape[-1]), device=device, dtype=torch.float32)
            drop_w = torch.tensor([True, False], device=device)
            drop_s = torch.tensor([True, True], device=device)

            for i in range(steps):
                if i == mid_idx:
                    x_mid = x.clone()
                t_2 = torch.full((2,), i * dt, device=device, dtype=torch.float32)
                v_out = flow_model(
                    x.expand(2, -1, -1),
                    t_2,
                    wh_2,
                    spk_2,
                    mask=None,
                    drop_w=drop_w,
                    drop_s=drop_s,
                )
                v_u, v_w = v_out[0:1], v_out[1:2]
                x = x + dt * (v_u + w_wh * (v_w - v_u))

        mel_pred = x * mel_std + mel_mean

        try:
            wav_tensor = vocos.decode(mel_pred.to(vocos_device))
        except (NotImplementedError, RuntimeError):
            vocos_cpu = vocos.to("cpu")
            STATE["vocos"] = vocos_cpu
            STATE["vocos_device"] = torch.device("cpu")
            wav_tensor = vocos_cpu.decode(mel_pred.cpu())

        wav_np = wav_tensor.squeeze(0).clamp(-1.0, 1.0).cpu().numpy()

    gradcam_payload: dict[str, Any] | None = None
    if include_gradcam:
        gradcam_payload = _compute_gradcam_payload(
            flow_model=flow_model,
            x_mid=x_mid,
            wh_al=wh_al,
            mel_pred=mel_pred,
            spk_emb=spk_emb_used,
            t_mid=t_mid,
            device=device,
        )

    infer_ms = int(round((time.perf_counter() - t0) * 1000))
    dur_sec = len(wav_np) / float(TARGET_SR)

    buf = io.BytesIO()
    sf.write(buf, wav_np, TARGET_SR, format="WAV", subtype="PCM_16")
    buf.seek(0)
    wav_bytes = buf.getvalue()

    if gradcam_payload is not None:
        return JSONResponse(
            content={
                "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                "sample_rate": TARGET_SR,
                "duration_sec": round(dur_sec, 2),
                "inference_ms": infer_ms,
                "gradcam": gradcam_payload,
            }
        )

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Inference-Ms": str(infer_ms),
            "X-Duration-Sec": f"{dur_sec:.2f}",
            "X-Sample-Rate": str(TARGET_SR),
        },
    )
