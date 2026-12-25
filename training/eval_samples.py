import json
import os
import soundfile as sf
import torch
import torch.nn.functional as F
from vocos import Vocos

from flow_unet import FlowUNet

DATA_DIR = "/kaggle/tmp/data"
FEATS_DIR = "/kaggle/tmp/feats"
CKPT_DIR = "/kaggle/working/vctk_w2n_ckpts"
RUN_DIR = os.path.join(CKPT_DIR, "flow_full")
OUT_DIR = "/kaggle/working/samples"
os.makedirs(OUT_DIR, exist_ok=True)

STEPS = 32
W_WH = 1.5
W_SPK = 2.0

device = "cuda" if torch.cuda.is_available() else "cpu"
ecapa_store = torch.load(os.path.join(CKPT_DIR, "ecapa_embs.pt"), weights_only=False)
vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device).eval()

with open(os.path.join(FEATS_DIR, "val_index.jsonl")) as f:
    val_idx = {(r["speaker"], r["utt_id"]): r for r in (json.loads(l) for l in f if l.strip())}
with open(os.path.join(DATA_DIR, "val_manifest.jsonl")) as f:
    val_man = [json.loads(l) for l in f if l.strip()]

picks, used_spks = [], set()
for method in ["lpc", "glottal", "parselmouth"]:
    cands = [m for m in val_man if m["method"] == method and 2.0 <= m["dur_sec"] <= 5.0 and (m["speaker"], m["utt_id"]) in val_idx]
    if not cands:
        cands = [m for m in val_man if m["method"] == method and (m["speaker"], m["utt_id"]) in val_idx]
    chosen = next((m for m in cands if m["speaker"] not in used_spks), cands[0])
    picks.append(chosen)
    used_spks.add(chosen["speaker"])


def get_loo_spk(spk, utt_id):
    pool = ecapa_store["spk_to_utts"][spk]
    if len(pool) > 1:
        n = len(pool)
        loo = (ecapa_store["spk_mean"][spk].float() * n - ecapa_store["embs"][utt_id].float()) / (n - 1)
        return F.normalize(loo, dim=0)
    return ecapa_store["spk_mean"][spk].float()


def _stat(v):
    return v.to(device).float() if isinstance(v, torch.Tensor) else float(v)


@torch.inference_mode()
def generate_wav(model, mel_stats, wh_al, spk_emb, seed):
    t_mel = wh_al.shape[-1]
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((1, 100, t_mel), generator=g, device=device, dtype=torch.float32)

    wh_3 = wh_al.expand(3, -1, -1)
    spk_3 = spk_emb.expand(3, -1)
    drop_w = torch.tensor([True, False, False], device=device)
    drop_s = torch.tensor([True, True, False], device=device)

    dt = 1.0 / STEPS
    for i in range(STEPS):
        t_3 = torch.full((3,), i * dt, device=device, dtype=torch.float32)
        v_out = model(x.expand(3, -1, -1), t_3, wh_3, spk_3, mask=None, drop_w=drop_w, drop_s=drop_s)
        v_u, v_w, v_f = v_out[0:1], v_out[1:2], v_out[2:3]
        x = x + dt * (v_u + W_WH * (v_w - v_u) + W_SPK * (v_f - v_w))

    mel_pred = x * _stat(mel_stats["std"]) + _stat(mel_stats["mean"])
    return vocos.decode(mel_pred).squeeze(0).clamp(-1.0, 1.0).cpu().numpy()


ckpt_names = ["best.pt", "ema_ep10.pt", "ema_ep15.pt", "ema_ep20.pt", "ema_ep25.pt", "last.pt"]
loaded = []
print("=== Checkpoints ===")
for name in ckpt_names:
    p = os.path.join(RUN_DIR, name)
    if not os.path.exists(p):
        continue
    ckpt = torch.load(p, map_location=device, weights_only=False)
    m = FlowUNet(**ckpt["model_cfg"]).to(device).eval()
    m.load_state_dict(ckpt["ema"])
    ep = ckpt.get("epoch", -1) + 1
    vl = ckpt.get("val_loss", float("nan"))
    print(f"{name}: epoch={ep} | step={ckpt.get('step', '?')} | val_loss={vl:.4f}")
    loaded.append((name.replace(".pt", ""), m, ckpt["mel_stats"], ep))

for k, m in enumerate(picks):
    rec = val_idx[(m["speaker"], m["utt_id"])]
    mel_gt = torch.load(os.path.join(FEATS_DIR, rec["mel_rel"]), weights_only=True).float()
    wh = torch.load(os.path.join(FEATS_DIR, rec["wh_rel"]), weights_only=True).float()
    wh_al = F.interpolate(wh.transpose(0, 1).unsqueeze(0), size=mel_gt.shape[-1], mode="linear", align_corners=False).to(device)
    spk = get_loo_spk(m["speaker"], m["utt_id"]).unsqueeze(0).to(device)

    base = f"{m['speaker']}_{m['utt_id']}_{m['method']}"
    clean_wav, sr_c = sf.read(os.path.join(DATA_DIR, m["clean_path"]), dtype="float32")
    wh_wav, sr_w = sf.read(os.path.join(DATA_DIR, m["whisper_path"]), dtype="float32")
    sf.write(os.path.join(OUT_DIR, f"{base}_0_whisper.wav"), wh_wav, sr_w)
    sf.write(os.path.join(OUT_DIR, f"{base}_1_clean.wav"), clean_wav, sr_c)

    for tag, mdl, ms, ep in loaded:
        pred = generate_wav(mdl, ms, wh_al, spk, seed=100 + k)
        sf.write(os.path.join(OUT_DIR, f"{base}_{tag}_ep{ep}.wav"), pred, 24000)

print(f"Saved {len(os.listdir(OUT_DIR))} audio files to {OUT_DIR}")
