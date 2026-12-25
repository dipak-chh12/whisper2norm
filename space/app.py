import math
import os
import shutil
import subprocess
import tempfile
from typing import Any

import gradio as gr
from huggingface_hub import hf_hub_download
import librosa
import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
import spaces
import torch
import torch.nn.functional as F
from transformers import WhisperFeatureExtractor, WhisperModel
from vocos import Vocos

try:
    from speechbrain.inference.speaker import EncoderClassifier
except ImportError:
    from speechbrain.pretrained import EncoderClassifier

from flow_unet import FlowUNet

MODEL_REPO = os.environ.get("W2N_MODEL_REPO", "dip999999/whisper2normal")
WHISPER_ID = "openai/whisper-base"
ECAPA_ID = "speechbrain/spkrec-ecapa-voxceleb"
VOCOS_ID = "charactr/vocos-mel-24khz"

WHISPER_SR = 16000
TARGET_SR = 24000
MAX_DURATION_SEC = 15.0
MIN_SAMPLES = 1600

# Download best checkpoint from Hugging Face model repo and load all models ONCE on CPU
CKPT_PATH = hf_hub_download(repo_id=MODEL_REPO, filename="best.pt")
_ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)

flow_model = FlowUNet(**_ckpt["model_cfg"]).cpu().eval()
flow_model.load_state_dict(_ckpt.get("ema") or _ckpt["model"])

_mel_stats = _ckpt["mel_stats"]
MEL_MEAN_RAW: Any = _mel_stats["mean"]
MEL_STD_RAW: Any = _mel_stats["std"]

w_fe = WhisperFeatureExtractor.from_pretrained(WHISPER_ID)
w_enc = WhisperModel.from_pretrained(WHISPER_ID).get_encoder().cpu().eval()
spk_enc = EncoderClassifier.from_hparams(
    source=ECAPA_ID,
    run_opts={"device": "cpu"},
)
spk_enc.eval()
vocos = Vocos.from_pretrained(VOCOS_ID).cpu().eval()


def _stat_on_device(val: Any, device: torch.device) -> torch.Tensor | float:
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=torch.float32)
        if t.ndim == 1:
            return t.view(1, -1, 1)
        if t.ndim == 2:
            return t.unsqueeze(0)
        return t
    return float(val)


def _load_and_validate_audio(audio_path: str) -> np.ndarray:
    wav: np.ndarray
    sr: int
    try:
        wav, sr = sf.read(audio_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
    except Exception:
        if shutil.which("ffmpeg") is not None:
            tmp_fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
            os.close(tmp_fd)
            try:
                proc = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        audio_path,
                        "-ac",
                        "1",
                        "-ar",
                        str(WHISPER_SR),
                        "-f",
                        "wav",
                        tmp_wav,
                    ],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode == 0:
                    wav, sr = sf.read(tmp_wav, dtype="float32")
                    if wav.ndim > 1:
                        wav = wav.mean(axis=1)
                else:
                    wav, sr = librosa.load(audio_path, sr=None, mono=False)
                    if wav.ndim > 1:
                        wav = wav.mean(axis=0)
                    wav = wav.astype(np.float32)
            finally:
                if os.path.exists(tmp_wav):
                    try:
                        os.unlink(tmp_wav)
                    except OSError:
                        pass
        else:
            wav, sr = librosa.load(audio_path, sr=None, mono=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=0)
            wav = wav.astype(np.float32)

    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    dur_sec = len(wav) / float(sr) if sr > 0 else 0.0
    if dur_sec > MAX_DURATION_SEC:
        raise gr.Error(
            f"Audio clip is {dur_sec:.1f}s long. Maximum supported length is {int(MAX_DURATION_SEC)} seconds."
        )
    if dur_sec < 0.1:
        raise gr.Error("Audio clip is too short (minimum 0.1 seconds).")

    if sr != WHISPER_SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=WHISPER_SR).astype(np.float32)

    if len(wav) < MIN_SAMPLES:
        raise gr.Error("Audio clip is too short after resampling (minimum 0.1 seconds).")

    sos = butter(4, 200.0, btype="highpass", fs=WHISPER_SR, output="sos")
    wav = sosfilt(sos, wav).astype(np.float32)
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        wav = (wav / peak) * 0.8
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


@spaces.GPU(duration=20)
def convert(
    audio: str | None,
    w_wh: float = 1.5,
    steps: int = 32,
    seed: int = 42,
) -> str:
    if not audio:
        raise gr.Error("Please upload or record a whisper audio clip.")

    try:
        w16 = _load_and_validate_audio(audio)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        steps = max(4, min(60, int(steps)))
        w_wh = float(np.clip(w_wh, 0.5, 3.0))
        seed = int(seed)

        w_enc.to(device)
        flow_model.to(device)
        vocos.to(device)

        mel_mean = _stat_on_device(MEL_MEAN_RAW, device)
        mel_std = _stat_on_device(MEL_STD_RAW, device)

        try:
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

                gen = torch.Generator(device="cpu").manual_seed(seed)
                x = torch.randn((1, 100, t_mel), generator=gen, dtype=torch.float32).to(device)

                wh_2 = wh_al.expand(2, -1, -1)
                spk_2 = torch.zeros(
                    (2, flow_model.null_spk.shape[-1]),
                    device=device,
                    dtype=torch.float32,
                )
                drop_w = torch.tensor([True, False], device=device)
                drop_s = torch.tensor([True, True], device=device)

                dt = 1.0 / steps
                for i in range(steps):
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
                wav_out = vocos.decode(mel_pred).squeeze(0).clamp(-1.0, 1.0).cpu().numpy()
        finally:
            w_enc.cpu()
            flow_model.cpu()
            vocos.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        out_fd, out_path = tempfile.mkstemp(suffix=".wav")
        os.close(out_fd)
        sf.write(out_path, wav_out, TARGET_SR, format="WAV", subtype="PCM_16")
        return out_path
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Conversion failed: {exc}") from exc


demo = gr.Interface(
    fn=convert,
    inputs=[
        gr.Audio(type="filepath", label="Whisper input"),
    ],
    outputs=gr.Audio(label="Converted speech"),
    title="whisper2normal",
    description="Convert whispered English speech (<= 15s) into natural 24 kHz voiced speech via OT-CFM.",
    api_name="convert",
)

if __name__ == "__main__":
    demo.launch()
