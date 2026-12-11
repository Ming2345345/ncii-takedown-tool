"""純 PyTorch 實作 DINOv2 ViT-S/14 推論載入器（無須 timm / xformers / 聯網）。

用於在 Mac（MPS / CPU）與 Jetson（CUDA / CPU）以完全相同的原始 float32 權重
載入 Meta 官方 `dinov2_vits14_pretrain.pth`（Apache-2.0），產出 384 維 L2 正規化特徵向量。
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int = 518, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 384):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(b, n, c)
        return self.proj(x)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads=num_heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class Dinov2ViTS14(nn.Module):
    def __init__(self, embed_dim: int = 384, depth: int = 12, num_heads: int = 6, patch_size: int = 14):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, embed_dim))
        self.patch_embed = PatchEmbed(img_size=518, patch_size=patch_size, embed_dim=embed_dim)
        self.blocks = nn.ModuleList([Block(dim=embed_dim, num_heads=num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def _interpolate_pos_embed(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        n_patches = x.shape[1] - 1
        n_pos = self.pos_embed.shape[1] - 1
        if n_patches == n_pos and h == w:
            return self.pos_embed
        cls_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:]
        orig_size = int(math.sqrt(n_pos))
        patch_pos = patch_pos.reshape(1, orig_size, orig_size, self.embed_dim).permute(0, 3, 1, 2)
        new_h = h // self.patch_size
        new_w = w // self.patch_size
        patch_pos = F.interpolate(
            patch_pos.float(),
            size=(new_h, new_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).to(x.dtype)
        patch_pos = patch_pos.permute(0, 2, 3, 1).flatten(1, 2)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x = self.patch_embed(x)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self._interpolate_pos_embed(x, h, w)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        cls_out = x[:, 0]
        return F.normalize(cls_out, p=2, dim=-1)


def load_dinov2_vits14(weights_path: str | Path, device: str | torch.device = "cpu") -> Dinov2ViTS14:
    model = Dinov2ViTS14()
    sd = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if k != "mask_token"}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model.to(device=device, dtype=torch.float32)


if __name__ == "__main__":
    import timm

    weights = Path(__file__).resolve().parent / "models" / "dinov2_vits14_pretrain.pth"
    m_ours = load_dinov2_vits14(weights, "cpu")
    m_timm = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=False, dynamic_img_size=True).eval()
    sd = torch.load(str(weights), map_location="cpu", weights_only=True)
    m_timm.load_state_dict(sd, strict=False)
    x = torch.randn(2, 3, 322, 322, dtype=torch.float32)
    with torch.no_grad():
        y1 = m_ours(x)
        y2 = F.normalize(m_timm(x), p=2, dim=-1)
    diff = (y1 - y2).abs().max().item()
    print(f"standalone vs timm max abs diff: {diff:.2e}, shape={tuple(y1.shape)}, dtype={y1.dtype}")
    assert diff < 1e-4, f"Mismatch too large: {diff}"
    print("OK")
