import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    args = (t.float() * 1000.0)[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb_proj(F.silu(emb)).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class AxialAttention2D(nn.Module):
    """Frequency-axis followed by time-axis multi-head self-attention via SDPA."""

    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.head_dim = ch // heads

        self.norm_f = nn.GroupNorm(min(8, ch), ch)
        self.qkv_f = nn.Linear(ch, ch * 3, bias=False)
        self.proj_f = nn.Linear(ch, ch)

        self.norm_t = nn.GroupNorm(min(8, ch), ch)
        self.qkv_t = nn.Linear(ch, ch * 3, bias=False)
        self.proj_t = nn.Linear(ch, ch)

    def _attend(self, seq: torch.Tensor, qkv_layer: nn.Linear, proj_layer: nn.Linear) -> torch.Tensor:
        n, s, c = seq.shape
        qkv = qkv_layer(seq).reshape(n, s, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(n, s, c)
        return proj_layer(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, f, t = x.shape

        # Frequency attention: (B*T, F, C)
        hf = self.norm_f(x).permute(0, 3, 2, 1).reshape(b * t, f, c)
        hf = self._attend(hf, self.qkv_f, self.proj_f).reshape(b, t, f, c).permute(0, 3, 2, 1)
        x = x + hf

        # Time attention: (B*F, T, C)
        ht = self.norm_t(x).permute(0, 2, 3, 1).reshape(b * f, t, c)
        ht = self._attend(ht, self.qkv_t, self.proj_t).reshape(b, f, t, c).permute(0, 3, 1, 2)
        return x + ht


class UpBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class FlowUNet(nn.Module):
    def __init__(
        self,
        n_mels: int = 100,
        pad_mels: int = 112,
        base_ch: int = 64,
        whisper_dim: int = 512,
        spk_dim: int = 192,
        cond_ch: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert pad_mels >= n_mels and pad_mels % 8 == 0, "pad_mels must be >= n_mels and divisible by 8"
        self.n_mels = n_mels
        self.pad_mels = pad_mels
        self.pad_f = pad_mels - n_mels

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        emb_dim = c3

        # Static vertical frequency coordinate in [-1, 1]
        self.register_buffer(
            "freq_coord",
            torch.linspace(-1.0, 1.0, pad_mels).view(1, 1, pad_mels, 1),
        )
        self.null_spk = nn.Parameter(torch.zeros(1, spk_dim))

        # Global conditioning: timestep + speaker embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(c1, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.spk_mlp = nn.Sequential(
            nn.Linear(spk_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        # Frame-aligned Whisper feature projection
        self.whisper_proj = nn.Sequential(
            nn.Conv1d(whisper_dim, c3, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, c3), c3),
            nn.SiLU(),
            nn.Conv1d(c3, cond_ch, kernel_size=1),
        )

        # Input channels: noisy mel (1) + whisper cond (cond_ch) + freq coord (1)
        self.in_conv = nn.Conv2d(1 + cond_ch + 1, c1, kernel_size=3, padding=1)

        # Encoder
        self.enc0_0 = ResBlock2D(c1, c1, emb_dim, dropout)
        self.enc0_1 = ResBlock2D(c1, c1, emb_dim, dropout)
        self.down0 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)

        self.enc1_0 = ResBlock2D(c2, c2, emb_dim, dropout)
        self.enc1_1 = ResBlock2D(c2, c2, emb_dim, dropout)
        self.down1 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)

        self.enc2_0 = ResBlock2D(c3, c3, emb_dim, dropout)
        self.enc2_1 = ResBlock2D(c3, c3, emb_dim, dropout)
        self.down2 = nn.Conv2d(c3, c3, kernel_size=3, stride=2, padding=1)

        # Bottleneck
        self.mid_res0 = ResBlock2D(c3, c3, emb_dim, dropout)
        self.mid_attn = AxialAttention2D(c3, heads=4)
        self.mid_res1 = ResBlock2D(c3, c3, emb_dim, dropout)

        # Decoder
        self.up2 = UpBlock2D(c3, c3)
        self.dec2_0 = ResBlock2D(c3 + c3, c3, emb_dim, dropout)
        self.dec2_1 = ResBlock2D(c3 + c3, c3, emb_dim, dropout)

        self.up1 = UpBlock2D(c3, c2)
        self.dec1_0 = ResBlock2D(c2 + c2, c2, emb_dim, dropout)
        self.dec1_1 = ResBlock2D(c2 + c2, c2, emb_dim, dropout)

        self.up0 = UpBlock2D(c2, c1)
        self.dec0_0 = ResBlock2D(c1 + c1, c1, emb_dim, dropout)
        self.dec0_1 = ResBlock2D(c1 + c1, c1, emb_dim, dropout)

        # Output velocity head (zero-initialized for stable start)
        self.out_conv = nn.Sequential(
            nn.GroupNorm(min(8, c1), c1),
            nn.SiLU(),
            nn.Conv2d(c1, 1, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.out_conv[-1].weight)
        nn.init.zeros_(self.out_conv[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        whisper: torch.Tensor,
        spk: torch.Tensor,
        mask: torch.Tensor | None = None,
        drop_w: torch.Tensor | None = None,
        drop_s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, _, t_orig = x.shape
        t_pad = (8 - (t_orig % 8)) % 8

        # Pad frequency to pad_mels and time to a multiple of 8
        x_2d = x.unsqueeze(1)
        if self.pad_f > 0 or t_pad > 0:
            x_2d = F.pad(x_2d, (0, t_pad, 0, self.pad_f))
        wh_in = F.pad(whisper, (0, t_pad)) if t_pad > 0 else whisper

        # Global conditioning (time + speaker with optional dropout)
        t_feat = sinusoidal_time_embedding(t, self.time_mlp[0].in_features).to(x.dtype)
        t_emb = self.time_mlp(t_feat)

        if drop_s is not None:
            ds = drop_s.bool()[:, None]
            spk_in = torch.where(ds, self.null_spk.to(spk.dtype).expand_as(spk), spk)
        else:
            spk_in = spk
        cond = t_emb + self.spk_mlp(spk_in)

        # Whisper conditioning (mask padded frames + optional dropout)
        wh = self.whisper_proj(wh_in)
        if mask is not None:
            m = F.pad(mask, (0, t_pad)) if t_pad > 0 else mask
            wh = wh * m.to(wh.dtype)
        if drop_w is not None:
            wh = wh.masked_fill(drop_w.bool()[:, None, None], 0.0)

        t_full = t_orig + t_pad
        wh_2d = wh.unsqueeze(2).expand(-1, -1, self.pad_mels, -1)
        freq = self.freq_coord.to(x_2d.dtype).expand(b, 1, self.pad_mels, t_full)

        h = self.in_conv(torch.cat([x_2d, wh_2d, freq], dim=1))

        # Encoder
        s0_a = self.enc0_0(h, cond)
        s0_b = self.enc0_1(s0_a, cond)
        h = self.down0(s0_b)

        s1_a = self.enc1_0(h, cond)
        s1_b = self.enc1_1(s1_a, cond)
        h = self.down1(s1_b)

        s2_a = self.enc2_0(h, cond)
        s2_b = self.enc2_1(s2_a, cond)
        h = self.down2(s2_b)

        # Bottleneck
        h = self.mid_res0(h, cond)
        h = self.mid_attn(h)
        h = self.mid_res1(h, cond)

        # Decoder
        h = self.up2(h)
        h = self.dec2_0(torch.cat([h, s2_b], dim=1), cond)
        h = self.dec2_1(torch.cat([h, s2_a], dim=1), cond)

        h = self.up1(h)
        h = self.dec1_0(torch.cat([h, s1_b], dim=1), cond)
        h = self.dec1_1(torch.cat([h, s1_a], dim=1), cond)

        h = self.up0(h)
        h = self.dec0_0(torch.cat([h, s0_b], dim=1), cond)
        h = self.dec0_1(torch.cat([h, s0_a], dim=1), cond)

        out = self.out_conv(h)
        return out[:, 0, : self.n_mels, :t_orig]
