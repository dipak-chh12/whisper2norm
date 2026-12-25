import json
import math
import os
import shutil
import time

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import WhisperFeatureExtractor, WhisperModel
from vocos import Vocos

DATA_DIR = "/kaggle/tmp/data"
FEATS_DIR = "/kaggle/tmp/feats"
CKPT_DIR = "/kaggle/working/vctk_w2n_ckpts"
ECAPA_PATH = os.path.join(CKPT_DIR, "ecapa_embs.pt")
SAVED_MEL_STATS = os.path.join(CKPT_DIR, "mel_stats.pt")

WHISPER_ID = "openai/whisper-base"
VOCOS_ID = "charactr/vocos-mel-24khz"
TARGET_SR = 24000
WHISPER_SR = 16000

BATCH_SIZE = 32
NUM_WORKERS = 2


class ExtractDataset(Dataset):
    def __init__(self, items, data_dir, feats_dir, whisper_id):
        self.items = items
        self.data_dir = data_dir
        self.feats_dir = feats_dir
        self.whisper_id = whisper_id
        self._w_fe = None

    def _get_fe(self):
        if self._w_fe is None:
            self._w_fe = WhisperFeatureExtractor.from_pretrained(self.whisper_id, local_files_only=True)
        return self._w_fe

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        m = self.items[idx]
        spk, utt_id = m["speaker"], m["utt_id"]
        mel_rel = f"mel/{spk}/{utt_id}.pt"
        wh_rel = f"wh/{spk}/{utt_id}.pt"
        mel_abs = os.path.join(self.feats_dir, mel_rel)
        wh_abs = os.path.join(self.feats_dir, wh_rel)

        rec = {
            "utt_id": utt_id,
            "speaker": spk,
            "split": m["split"],
            "mel_rel": mel_rel,
            "wh_rel": wh_rel,
        }
        if os.path.exists(mel_abs) and os.path.exists(wh_abs):
            return {"rec": rec, "cached": True}

        w24, sr24 = sf.read(os.path.join(self.data_dir, m["clean_path"]), dtype="float32")
        if w24.ndim > 1:
            w24 = w24.mean(axis=1)
        if sr24 != TARGET_SR:
            w24 = librosa.resample(w24, orig_sr=sr24, target_sr=TARGET_SR).astype(np.float32)

        w16, sr16 = sf.read(os.path.join(self.data_dir, m["whisper_path"]), dtype="float32")
        if w16.ndim > 1:
            w16 = w16.mean(axis=1)
        if sr16 != WHISPER_SR:
            w16 = librosa.resample(w16, orig_sr=sr16, target_sr=WHISPER_SR).astype(np.float32)

        inp = self._get_fe()(w16, sampling_rate=WHISPER_SR, return_tensors="np").input_features[0]
        n_wh = max(1, min(1500, math.ceil(len(w16) / 320.0)))

        return {
            "rec": rec,
            "cached": False,
            "mel_abs": mel_abs,
            "wh_abs": wh_abs,
            "w24": w24,
            "inp": inp,
            "n_wh": n_wh,
        }


def atomic_save(tensor, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(tensor, tmp)
    os.replace(tmp, path)


def run_split(split, valid_utts, valid_spks, vocos, w_enc, device, compute_stats=False):
    manifest_path = os.path.join(DATA_DIR, f"{split}_manifest.jsonl")
    with open(manifest_path, "r", encoding="utf-8") as f:
        raw_items = [json.loads(line) for line in f if line.strip()]

    items = [m for m in raw_items if m["utt_id"] in valid_utts and m["speaker"] in valid_spks]
    ds = ExtractDataset(items, DATA_DIR, FEATS_DIR, WHISPER_ID)
    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=lambda b: b,
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
    )

    sum_c = np.zeros(100, dtype=np.float64)
    sumsq_c = np.zeros(100, dtype=np.float64)
    n_frames = 0
    index_records = []
    t0 = time.time()

    for batch in tqdm(loader, desc=split, unit="batch"):
        for x in batch:
            index_records.append(x["rec"])
        todo = [x for x in batch if not x["cached"]]
        if not todo:
            continue

        inp_t = torch.from_numpy(np.stack([x["inp"] for x in todo], axis=0)).to(device, non_blocking=True)
        with torch.inference_mode():
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    hs = w_enc(input_features=inp_t).last_hidden_state
            else:
                hs = w_enc(input_features=inp_t).last_hidden_state

            for i, x in enumerate(todo):
                wh_i = hs[i, : x["n_wh"], :].clone().contiguous().half().cpu()
                w24_t = torch.from_numpy(x["w24"]).float().to(device).unsqueeze(0)
                mel_i = vocos.feature_extractor(w24_t).squeeze(0).clone().contiguous()

                if compute_stats:
                    m_np = mel_i.double().cpu().numpy()
                    sum_c += m_np.sum(axis=1)
                    sumsq_c += (m_np ** 2).sum(axis=1)
                    n_frames += m_np.shape[1]

                atomic_save(wh_i, x["wh_abs"])
                atomic_save(mel_i.half().cpu(), x["mel_abs"])

    assert len(index_records) > 0, f"No records extracted for {split}"
    out_idx = os.path.join(FEATS_DIR, f"{split}_index.jsonl")
    with open(out_idx, "w", encoding="utf-8") as f:
        for rec in index_records:
            f.write(json.dumps(rec) + "\n")

    print(f"[{split}] done in {(time.time() - t0)/60:.1f} min -> {out_idx} ({len(index_records)} clips)")

    if compute_stats and n_frames > 0:
        mean = sum_c / n_frames
        std = np.sqrt(np.maximum(sumsq_c / n_frames - mean ** 2, 1e-8))
        return mean, std
    return None, None


def main():
    os.makedirs(FEATS_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ecapa_store = torch.load(ECAPA_PATH, weights_only=False)
    valid_utts = set(ecapa_store["embs"].keys())
    valid_spks = set(ecapa_store["spk_mean"].keys())
    print(f"Device: {device} | ECAPA cache: {len(valid_spks)} spks, {len(valid_utts)} utts")

    _ = WhisperFeatureExtractor.from_pretrained(WHISPER_ID)
    w_full = WhisperModel.from_pretrained(WHISPER_ID)
    w_enc = w_full.get_encoder().to(device).eval()
    del w_full
    vocos = Vocos.from_pretrained(VOCOS_ID).to(device).eval()
    if device == "cuda":
        torch.cuda.empty_cache()

    run_split("val", valid_utts, valid_spks, vocos, w_enc, device, compute_stats=False)
    mean, std = run_split("train", valid_utts, valid_spks, vocos, w_enc, device, compute_stats=True)

    dst_stats = os.path.join(FEATS_DIR, "mel_stats.pt")
    shutil.copy2(SAVED_MEL_STATS, dst_stats)

    if mean is not None:
        saved = torch.load(SAVED_MEL_STATS, weights_only=False)
        s_mean = saved["mean"].detach().cpu().numpy() if isinstance(saved["mean"], torch.Tensor) else np.asarray(saved["mean"], dtype=np.float64)
        s_std = saved["std"].detach().cpu().numpy() if isinstance(saved["std"], torch.Tensor) else np.asarray(saved["std"], dtype=np.float64)
        s_mean = np.squeeze(s_mean)
        s_std = np.squeeze(s_std)
        calc_mean = float(mean.mean()) if s_mean.ndim == 0 else mean
        calc_std = float(std.mean()) if s_std.ndim == 0 else std
        print(
            f"Mel stats check | max|mean_diff|={np.max(np.abs(calc_mean - s_mean)):.4f} | "
            f"max|std_diff|={np.max(np.abs(calc_std - s_std)):.4f}"
        )


if __name__ == "__main__":
    main()
