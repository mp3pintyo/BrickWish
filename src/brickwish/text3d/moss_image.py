"""
MOSS-Image text -> picture, inference only, in plain PyTorch.

The network follows the reference code of OpenMOSS-Team/MOSS-Image-SFT (Apache License 2.0) and loads its weights; only
what one picture per prompt needs is here. The decoder of the latents is the FLUX.2 VAE from diffusers.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

REPO = 'OpenMOSS-Team/MOSS-Image-SFT'
SKIP_IN_NEGATIVE = 22  # the negative branch leaves this block out, as in the reference code


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * self.weight


def _gated(hidden, gate):
    return 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * 25 * torch.tanh(hidden / 25)


def _rotate(x, rope):
    cos, sin = rope
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


class _Attending(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)

    def attend(self, q, k, v, rope):
        q, k, v = (t.unflatten(-1, (self.heads, -1)) for t in (q, k, v))
        q, k = _rotate(self.q_norm(q), rope), _rotate(self.k_norm(k), rope)
        out = F.scaled_dot_product_attention(*(t.to(v.dtype).transpose(1, 2) for t in (q, k, v)))
        return out.transpose(1, 2).flatten(2)


class TextBlock(_Attending):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__(dim, heads)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.ffn_gate, self.ffn_up = nn.Linear(dim, ffn_dim), nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x, rope):
        x = x + self.proj(self.attend(*self.qkv(self.norm1(x)).chunk(3, -1), rope))
        y = self.norm2(x)
        return x + self.ffn_down(_gated(self.ffn_up(y), self.ffn_gate(y)))


class TextProjection(nn.Module):
    def __init__(self, text_dim, dim, ffn_dim, heads):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList(TextBlock(dim, ffn_dim, heads) for _ in range(2))

    def forward(self, x, rope):
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, rope)
        return x


class Block(_Attending):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__(dim, heads)
        self.proj = nn.ModuleDict({name: nn.Linear(dim, dim, bias=False) for name in 'qkvo'})
        self.proj['ffn_up_gate'] = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj['ffn_down'] = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x, rope, modulation):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation
        p = self.proj
        y = self.norm1(x) * (1 + scale_a) + shift_a
        x = x + p['o'](self.attend(p['q'](y), p['k'](y), p['v'](y), rope)) * gate_a
        y = self.norm2(x) * (1 + scale_f) + shift_f
        return x + p['ffn_down'](_gated(*p['ffn_up_gate'](y).chunk(2, -1))) * gate_f


class MossTransformer(nn.Module):
    def __init__(self, dim=3072, ffn_dim=8192, num_heads=24, num_layers=42, text_dim=4096, freq_dim=256,
                 latent_channels=128, rope_base=10000.0, **_):
        super().__init__()
        self.freq_dim, self.rope_base, self.bands = freq_dim, rope_base, dim // num_heads // 8
        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = TextProjection(text_dim, dim, ffn_dim, num_heads)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList(Block(dim, ffn_dim, num_heads) for _ in range(num_layers))
        self.final_norm_video = RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def rope(self, height, width, text_length, device, dtype):
        """Rotations for the picture tokens followed by the text tokens; axes: reference, frame, row, column."""
        bands = 1 / self.rope_base ** (torch.arange(self.bands, device=device, dtype=torch.float32) / self.bands)
        rows, cols = torch.meshgrid(torch.arange(height, device=device) - (height - 1) / 2,
                                    torch.arange(width, device=device) - (width - 1) / 2, indexing='ij')
        place = torch.zeros(height * width + text_length, 4, device=device)
        place[:height * width, 1] = text_length
        place[:height * width, 2], place[:height * width, 3] = rows.flatten(), cols.flatten()
        place[height * width:, 1] = torch.arange(text_length, device=device)
        phase = (place[..., None] * bands).flatten(1)
        phase = torch.cat((phase, phase), -1)[None, :, None]
        return phase.cos().to(dtype), phase.sin().to(dtype)

    def forward(self, latents, t: float, context, skip=None):
        """latents (1, C, H, W), t in 0..1000, context (1, S, text_dim) -> velocity (1, C, H, W), float32"""
        dtype, device = self.video_embedder.weight.dtype, latents.device
        height, width = latents.shape[2:]
        n, half = height * width, self.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, device=device, dtype=torch.float64) / half)
        wave = torch.cat(((t * freq).cos(), (t * freq).sin()))[None].to(dtype)
        time = self.time_embedding(wave)
        modulation = self.shared_block_modulation(time).view(6, 1, 1, -1).unbind(0)
        shift, scale = self.video_head_modulation(time).view(2, 1, 1, -1).unbind(0)

        rope = self.rope(height, width, context.shape[1], device, dtype)
        text = self.text_embedder(context.to(dtype), tuple(r[:, n:] for r in rope))
        x = torch.cat((self.video_embedder(latents.flatten(2).transpose(1, 2).to(dtype)), text), 1)
        for i, layer in enumerate(self.layers):
            if i != skip:
                x = layer(x, rope, modulation)
        x = self.final_linear_video(self.final_norm_video(x[:, :n]) * (1 + scale) + shift)
        return x.transpose(1, 2).reshape(latents.shape).float()


def time_grid(steps: int, shift: float = 5.0, total: int = 1000) -> list[float]:
    """Noise levels from 1 to 0, snapped to the levels the model was trained on."""
    v = np.linspace(1, shift / (total + shift - 1), steps)
    v = shift * v / (1 + (shift - 1) * v)
    return sorted(set((np.round(v * total).clip(1, total) / total).tolist()), reverse=True) + [0.0]


def load_transformer(device='cuda', dtype=torch.bfloat16) -> MossTransformer:
    from huggingface_hub import snapshot_download
    from brickwish.text3d.weights import load_file
    folder = Path(snapshot_download(REPO, allow_patterns=['transformer/*.json', 'transformer/*.safetensors'])) / 'transformer'
    with torch.device('meta'):
        net = MossTransformer(**json.loads((folder / 'config.json').read_text()))
    expected = set(net.state_dict())
    for file in sorted(folder.glob('*.safetensors')):  # one shard at a time: little main memory is needed
        part = {k: v.to(dtype) for k, v in load_file(file, device=str(device)).items() if k != 'rope.bands'}
        net.load_state_dict(part, strict=False, assign=True)
        if unknown := set(part) - expected:
            raise ValueError(f'unexpected weights: {sorted(unknown)[:5]}')
        expected -= set(part)
    if expected:
        raise ValueError(f'missing weights: {sorted(expected)[:5]}')
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def sample(net: MossTransformer, context, negative, seed=0, size=512, steps=25, guidance=3.0, progress=None):
    """Text features -> latents (1, 128, size/16, size/16)."""
    device = net.video_embedder.weight.device
    noise = torch.Generator('cpu').manual_seed(seed)
    x = torch.randn(1, 128, size // 16, size // 16, generator=noise).to(device)
    grid = time_grid(steps)
    for i, (now, then) in enumerate(zip(grid, grid[1:])):
        v = net(x, now * 1000, context)
        if guidance != 1:
            u = net(x, now * 1000, negative, skip=SKIP_IN_NEGATIVE)
            v = u + guidance * (v - u)
        x = x + (then - now) * v
        if progress:
            progress((i + 1) / (len(grid) - 1))
    return x


@torch.inference_mode()
def decode(latents) -> Image.Image:
    from diffusers import AutoencoderKLFlux2
    vae = AutoencoderKLFlux2.from_pretrained(REPO, subfolder='vae', torch_dtype=torch.float32).to(latents.device).eval()
    std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
    z = latents * std + vae.bn.running_mean.view(1, -1, 1, 1)
    x = vae.decode(F.pixel_shuffle(z, 2), return_dict=False)[0][0]
    return Image.fromarray(((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy())
