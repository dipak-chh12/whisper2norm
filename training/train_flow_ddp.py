import copy
import csv
import datetime
import json
import math
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler

from flow_unet import FlowUNet

FEATS_DIR = "/kaggle/tmp/feats"
CKPT_DIR = "/kaggle/working/vctk_w2n_ckpts"
RUN_NAME = "flow_full"

CROP_FRAMES = 128
PER_GPU_BATCH = int(os.environ.get("PER_GPU_BATCH", "16"))
EPOCHS = 30
LR = 2e-4
MIN_LR_RATIO = 0.1
WARMUP_STEPS = 400
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
SIGMA_MIN = 1e-4

DROP_BOTH_PROB = 0.10
DROP_SPK_PROB = 0.10
SPK_JITTER_STD = 0.03
EMA_DECAY = 0.999
NUM_WORKERS = 2
SNAPSHOT_EPOCHS = {10, 15, 20, 25}

MODEL_CFG = dict(
    n_mels=100, pad_mels=112, base_ch=64, whisper_dim=512, spk_dim=192, cond_ch=32, dropout=0.1
)


class FlowDataset(Dataset):
    def __init__(self, index_path, feats_dir, mel_stats, ecapa_store, crop_frames, is_train, spk_jitter_std=0.0):
        with open(index_path) as f:
            self.items = [json.loads(line) for line in f if line.strip()]
        self.feats_dir = feats_dir
        self.mean = mel_stats["mean"]
        self.std = mel_stats["std"]
        self.embs = ecapa_store["embs"]
        self.spk_to_utts = ecapa_store["spk_to_utts"]
        self.spk_mean = ecapa_store["spk_mean"]
        self.crop_frames = crop_frames
        self.is_train = is_train
        self.spk_jitter_std = spk_jitter_std

    def __len__(self):
        return len(self.items)

    def _get_spk_emb(self, spk, utt_id):
        pool = self.spk_to_utts[spk]
        if len(pool) > 1:
            if self.is_train and torch.rand(1).item() < 0.8:
                idx = int(torch.randint(0, len(pool) - 1, (1,)).item())
                other = pool[idx] if pool[idx] != utt_id else pool[-1]
                return self.embs[other]
            n = len(pool)
            loo = (self.spk_mean[spk] * n - self.embs[utt_id]) / (n - 1)
            return F.normalize(loo, dim=0)
        return self.spk_mean[spk]

    def __getitem__(self, idx):
        item = self.items[idx]
        mel = torch.load(os.path.join(self.feats_dir, item["mel_rel"]), weights_only=True).float()
        wh = torch.load(os.path.join(self.feats_dir, item["wh_rel"]), weights_only=True).float()

        t_mel = mel.shape[-1]
        wh_al = F.interpolate(
            wh.transpose(0, 1).unsqueeze(0), size=t_mel, mode="linear", align_corners=False
        ).squeeze(0)
        mel = (mel - self.mean) / self.std

        spk_emb = self._get_spk_emb(item["speaker"], item["utt_id"])
        if self.is_train and self.spk_jitter_std > 0.0:
            spk_emb = F.normalize(spk_emb + self.spk_jitter_std * torch.randn_like(spk_emb), dim=0)

        cf = self.crop_frames
        if t_mel >= cf:
            s = int(torch.randint(0, t_mel - cf + 1, (1,)).item()) if self.is_train else (t_mel - cf) // 2
            mel = mel[:, s : s + cf]
            wh_al = wh_al[:, s : s + cf]
            mask = torch.ones(1, cf, dtype=torch.float32)
        else:
            pad = cf - t_mel
            mel = F.pad(mel, (0, pad))
            wh_al = F.pad(wh_al, (0, pad))
            mask = torch.zeros(1, cf, dtype=torch.float32)
            mask[:, :t_mel] = 1.0

        return mel, wh_al, spk_emb, mask


def get_lr(step, total_steps):
    if step < WARMUP_STEPS:
        return LR * float(step + 1) / float(max(WARMUP_STEPS, 1))
    progress = min(1.0, float(step - WARMUP_STEPS) / float(max(total_steps - WARMUP_STEPS, 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return LR * (MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine)


def flow_loss(model, x1, whisper, spk, mask, drop_w, drop_s):
    b = x1.shape[0]
    t = torch.rand(b, device=x1.device, dtype=x1.dtype)
    x0 = torch.randn_like(x1)
    x_t = (1.0 - (1.0 - SIGMA_MIN) * t[:, None, None]) * x0 + t[:, None, None] * x1
    v_target = x1 - (1.0 - SIGMA_MIN) * x0
    v_pred = model(x_t, t, whisper, spk, mask=mask, drop_w=drop_w, drop_s=drop_s)
    err = (v_pred - v_target) ** 2 * mask
    return err.sum() / (mask.sum() * x1.shape[1] + 1e-8)


def save_ckpt(path, payload):
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    device = torch.device(f"cuda:{local_rank}")

    try:
        torch.backends.cudnn.benchmark = True
        use_bf16 = torch.cuda.get_device_capability(local_rank)[0] >= 8 and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

        run_dir = os.path.join(CKPT_DIR, RUN_NAME)
        os.makedirs(run_dir, exist_ok=True)
        last_path = os.path.join(run_dir, "last.pt")
        best_path = os.path.join(run_dir, "best.pt")
        csv_path = os.path.join(run_dir, "metrics.csv")

        mel_stats = torch.load(os.path.join(FEATS_DIR, "mel_stats.pt"), weights_only=False)
        ecapa_store = torch.load(os.path.join(CKPT_DIR, "ecapa_embs.pt"), weights_only=False)

        start_epoch, global_step, best_val_loss = 0, 0, float("inf")
        ckpt = None
        if os.path.exists(last_path):
            ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
            mel_stats = ckpt.get("mel_stats", mel_stats)

        train_ds = FlowDataset(os.path.join(FEATS_DIR, "train_index.jsonl"), FEATS_DIR, mel_stats, ecapa_store, CROP_FRAMES, True, SPK_JITTER_STD)
        val_ds = FlowDataset(os.path.join(FEATS_DIR, "val_index.jsonl"), FEATS_DIR, mel_stats, ecapa_store, CROP_FRAMES, False, 0.0)

        train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=42, drop_last=True)
        val_subset = Subset(val_ds, list(range(rank, len(val_ds), world_size)))

        train_loader = DataLoader(train_ds, batch_size=PER_GPU_BATCH, sampler=train_sampler, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True, drop_last=True)
        val_loader = DataLoader(val_subset, batch_size=PER_GPU_BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)

        raw_model = FlowUNet(**MODEL_CFG).to(device)
        ema = copy.deepcopy(raw_model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)

        if rank == 0:
            n_params = sum(p.numel() for p in raw_model.parameters()) / 1e6
            print(f"DDP world_size={world_size} | FlowUNet params: {n_params:.2f}M | global_bs={PER_GPU_BATCH * world_size} | steps/epoch: {len(train_loader)} | amp: {amp_dtype}")

        optimizer = torch.optim.AdamW(raw_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        total_steps = EPOCHS * len(train_loader)

        if ckpt is not None:
            raw_model.load_state_dict(ckpt["model"])
            ema.load_state_dict(ckpt["ema"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if scaler.is_enabled() and "scaler" in ckpt:
                scaler.load_state_dict(ckpt["scaler"])
            start_epoch = ckpt["epoch"] + 1
            global_step = ckpt["step"]
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            if rank == 0:
                print(f"Resumed from epoch {start_epoch} (step {global_step} | best_val={best_val_loss:.4f})")

        del ckpt
        model = DDP(raw_model, device_ids=[local_rank], output_device=local_rank)
        torch.manual_seed(1234 + rank)
        torch.cuda.manual_seed_all(1234 + rank)

        if rank == 0 and not os.path.exists(csv_path):
            with open(csv_path, "w", newline="") as f:
                csv.writer(f).writerow(["epoch", "step", "train_loss", "val_loss", "lr", "minutes", "is_best"])

        for epoch in range(start_epoch, EPOCHS):
            train_sampler.set_epoch(epoch)
            model.train()
            ep_t0 = time.time()
            running_loss = 0.0

            for x1, wh, spk, mask in train_loader:
                x1 = x1.to(device, non_blocking=True)
                wh = wh.to(device, non_blocking=True)
                spk = spk.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)

                r = torch.rand(x1.shape[0], device=device)
                drop_w = r < DROP_BOTH_PROB
                drop_s = r < (DROP_BOTH_PROB + DROP_SPK_PROB)

                lr_now = get_lr(global_step, total_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    loss = flow_loss(model, x1, wh, spk, mask, drop_w, drop_s)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()

                decay = min(EMA_DECAY, (1.0 + global_step) / (10.0 + global_step))
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), raw_model.parameters()):
                        pe.lerp_(p, 1.0 - decay)

                running_loss += float(loss.item())
                global_step += 1

            lt = torch.tensor([running_loss, float(len(train_loader))], device=device, dtype=torch.float64)
            dist.all_reduce(lt, op=dist.ReduceOp.SUM)
            train_loss = (lt[0] / lt[1].clamp_min(1.0)).item()

            ema.eval()
            val_sum, val_cnt = 0.0, 0
            with torch.no_grad():
                for x1, wh, spk, mask in val_loader:
                    x1 = x1.to(device, non_blocking=True)
                    wh = wh.to(device, non_blocking=True)
                    spk = spk.to(device, non_blocking=True)
                    mask = mask.to(device, non_blocking=True)
                    zeros = torch.zeros(x1.shape[0], dtype=torch.bool, device=device)
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        l = flow_loss(ema, x1, wh, spk, mask, zeros, zeros)
                    val_sum += float(l.item()) * x1.shape[0]
                    val_cnt += x1.shape[0]

            vt = torch.tensor([val_sum, float(val_cnt)], device=device, dtype=torch.float64)
            dist.all_reduce(vt, op=dist.ReduceOp.SUM)
            val_loss = (vt[0] / vt[1].clamp_min(1.0)).item()

            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss

            if rank == 0:
                ep_min = (time.time() - ep_t0) / 60.0
                tag = " *best*" if is_best else ""
                print(f"Epoch {epoch+1:02d}/{EPOCHS} | step={global_step} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | lr={lr_now:.2e} | {ep_min:.2f} min{tag}")

                with open(csv_path, "a", newline="") as f:
                    csv.writer(f).writerow([epoch + 1, global_step, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{lr_now:.6e}", f"{ep_min:.2f}", int(is_best)])

                ema_payload = {
                    "ema": ema.state_dict(),
                    "epoch": epoch,
                    "step": global_step,
                    "mel_stats": mel_stats,
                    "model_cfg": MODEL_CFG,
                    "val_loss": val_loss,
                }
                if is_best:
                    save_ckpt(best_path, ema_payload)
                if (epoch + 1) in SNAPSHOT_EPOCHS:
                    save_ckpt(os.path.join(run_dir, f"ema_ep{epoch+1:02d}.pt"), ema_payload)

                save_ckpt(last_path, {
                    "model": raw_model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                    "step": global_step,
                    "mel_stats": mel_stats,
                    "model_cfg": MODEL_CFG,
                    "val_loss": val_loss,
                    "best_val_loss": best_val_loss,
                })

            dist.barrier()

        if rank == 0:
            print(f"Training complete. Latest: {last_path} | Best EMA: {best_path}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
