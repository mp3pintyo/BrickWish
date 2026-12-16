"""
TRELLIS.2 image -> coloured 3D mesh, in plain PyTorch: no compiled extensions, so it runs wherever PyTorch does.

Inference only, one object at a time, the 512 path (that is far more detail than a 20-stud brick model can show). The
networks follow microsoft/TRELLIS.2 (MIT License, Copyright (c) Microsoft Corporation) and load its weights; the
sparse convolution, attention and mesh extraction, which the original gets from CUDA extensions, are written here with
ordinary tensor operations.

  picture (RGBA cutout) --DINOv3--> features
     1. structure:  which cells of a 32^3 grid the surface passes through
     2. shape:      a latent per cell  -> decoder -> surface in a 512^3 grid
     3. texture:    a latent per cell  -> decoder -> colour per surface voxel
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO = 'microsoft/TRELLIS.2-4B'
REPO_STRUCTURE_DECODER = 'microsoft/TRELLIS-image-large'  # reused by TRELLIS.2 from the first TRELLIS
REPO_DINO = 'timm/vit_large_patch16_dinov3.lvd1689m'  # same weights as facebook/dinov3-vitl16, without a login wall
FILES = dict(structure='ckpts/ss_flow_img_dit_1_3B_64_bf16', shape='ckpts/slat_flow_img2shape_dit_1_3B_512_bf16',
             texture='ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16',
             shape_decoder='ckpts/shape_dec_next_dc_f16c32_fp16', texture_decoder='ckpts/tex_dec_next_dc_f16c32_fp16')
FILE_STRUCTURE_DECODER = 'ckpts/ss_dec_conv3d_16l8_fp16'


# ---------------------------------------------------------------- layers
class LayerNorm32(nn.LayerNorm):
    """Layer norm computed in float32 whatever the precision of the network."""
    def forward(self, x):
        w, b = (None if p is None else p.float() for p in (self.weight, self.bias))
        return F.layer_norm(x.float(), self.normalized_shape, w, b, self.eps).to(x.dtype)


class ChannelLayerNorm32(LayerNorm32):
    def forward(self, x):  # (B, C, ...)
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class HeadRMSNorm(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x):
        return (F.normalize(x.float(), dim=-1) * self.gamma * self.scale).to(x.dtype)


def rope_phases(coords: torch.Tensor, head_dim: int) -> torch.Tensor:
    """(N, 3) cell coordinates -> (N, head_dim / 2) complex rotations."""
    n = head_dim // 2 // 3
    freqs = 1.0 / 10000.0 ** (torch.arange(n, dtype=torch.float32, device=coords.device) / n)
    angle = (coords.float()[..., None] * freqs).flatten(1)
    angle = F.pad(angle, (0, head_dim // 2 - angle.shape[1]))
    return torch.polar(torch.ones_like(angle), angle)


def rotate(x, phases):
    c = torch.view_as_complex(x.float().unflatten(-1, (-1, 2))) * phases[:, None]
    return torch.view_as_real(c).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, dim, heads, context_dim=None):
        super().__init__()
        self.heads = heads
        self.cross = context_dim is not None
        if self.cross:
            self.to_q, self.to_kv = nn.Linear(dim, dim), nn.Linear(context_dim, 2 * dim)
        else:
            self.to_qkv = nn.Linear(dim, 3 * dim)
        self.q_rms_norm, self.k_rms_norm = HeadRMSNorm(dim // heads, heads), HeadRMSNorm(dim // heads, heads)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x, context=None, phases=None):  # (N, C)
        if self.cross:
            q = self.to_q(x).unflatten(-1, (self.heads, -1))
            k, v = self.to_kv(context).unflatten(-1, (2, self.heads, -1)).unbind(1)
        else:
            q, k, v = self.to_qkv(x).unflatten(-1, (3, self.heads, -1)).unbind(1)
        q, k = self.q_rms_norm(q), self.k_rms_norm(k)
        if phases is not None:
            q, k = rotate(q, phases), rotate(k, phases)
        h = F.scaled_dot_product_attention(*(t.transpose(0, 1)[None] for t in (q, k, v)))
        return self.to_out(h[0].transpose(0, 1).flatten(1))


class FeedForward(nn.Module):
    def __init__(self, dim, ratio):
        super().__init__()
        hidden = int(dim * ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate='tanh'), nn.Linear(hidden, dim))

    def forward(self, x):
        return self.mlp(x)


class DiTBlock(nn.Module):
    def __init__(self, dim, context_dim, heads, ratio):
        super().__init__()
        self.norm1 = LayerNorm32(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(dim, elementwise_affine=True, eps=1e-6)
        self.norm3 = LayerNorm32(dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(dim, heads)
        self.cross_attn = Attention(dim, heads, context_dim)
        self.mlp = FeedForward(dim, ratio)
        self.modulation = nn.Parameter(torch.zeros(6 * dim))

    def forward(self, x, mod, context, phases):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = (self.modulation + mod).to(mod.dtype).chunk(6, -1)
        x = x + self.self_attn(self.norm1(x) * (1 + scale_a) + shift_a, phases=phases) * gate_a
        x = x + self.cross_attn(self.norm2(x), context)
        return x + self.mlp(self.norm3(x) * (1 + scale_f) + shift_f) * gate_f


class TimestepEmbedder(nn.Module):
    def __init__(self, dim, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: float):
        half = self.freq_dim // 2
        w = self.mlp[0].weight
        angle = t * torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=w.device) / half)
        return self.mlp(torch.cat([angle.cos(), angle.sin()])[None].to(w.dtype))


class FlowTransformer(nn.Module):
    """The 1.3B transformer of all three stages. Works on a list of cells: (N, channels) features at (N, 3) cells."""
    def __init__(self, resolution, in_channels, out_channels, model_channels, cond_channels, num_blocks, num_heads,
                 mlp_ratio, **_):
        super().__init__()
        self.resolution, self.in_channels, self.out_channels = resolution, in_channels, out_channels
        self.head_dim = model_channels // num_heads
        self.t_embedder = TimestepEmbedder(model_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(model_channels, 6 * model_channels))
        self.input_layer = nn.Linear(in_channels, model_channels)
        self.blocks = nn.ModuleList(DiTBlock(model_channels, cond_channels, num_heads, mlp_ratio)
                                    for _ in range(num_blocks))
        self.out_layer = nn.Linear(model_channels, out_channels)

    def forward(self, x, t: float, context, phases):
        dtype = self.blocks[0].mlp.mlp[0].weight.dtype
        h = self.input_layer(x.to(self.input_layer.weight.dtype)).to(dtype)
        mod = self.adaLN_modulation(self.t_embedder(t)).to(dtype)
        context = context.to(dtype)
        for block in self.blocks:
            h = block(h, mod, context, phases)
        h = F.layer_norm(h.float(), h.shape[-1:])
        return self.out_layer(h.to(self.out_layer.weight.dtype)).float()


# ---------------------------------------------------------------- dense decoder of the structure
class ResBlock3d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1, self.norm2 = ChannelLayerNorm32(dim), ChannelLayerNorm32(dim)
        self.conv1, self.conv2 = nn.Conv3d(dim, dim, 3, padding=1), nn.Conv3d(dim, dim, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))


class UpsampleBlock3d(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.conv = nn.Conv3d(dim, out_dim * 8, 3, padding=1)

    def forward(self, x):
        x = self.conv(x)
        b, c, d, h, w = x.shape
        x = x.view(b, c // 8, 2, 2, 2, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(b, c // 8, 2 * d, 2 * h, 2 * w)


class StructureDecoder(nn.Module):
    def __init__(self, out_channels, latent_channels, num_res_blocks, num_res_blocks_middle, channels, **_):
        super().__init__()
        self.input_layer = nn.Conv3d(latent_channels, channels[0], 3, padding=1)
        self.middle_block = nn.Sequential(*(ResBlock3d(channels[0]) for _ in range(num_res_blocks_middle)))
        self.blocks = nn.ModuleList()
        for i, ch in enumerate(channels):
            self.blocks.extend(ResBlock3d(ch) for _ in range(num_res_blocks))
            if i < len(channels) - 1:
                self.blocks.append(UpsampleBlock3d(ch, channels[i + 1]))
        self.out_layer = nn.Sequential(ChannelLayerNorm32(channels[-1]), nn.SiLU(),
                                       nn.Conv3d(channels[-1], out_channels, 3, padding=1))

    def forward(self, x):
        h = self.middle_block(self.input_layer(x))
        for block in self.blocks:
            h = block(h)
        return self.out_layer(h)


# ---------------------------------------------------------------- sparse decoders of shape and texture
GRID = 2048  # larger than any coordinate, for packing a cell into one integer


def cell_keys(coords):
    c = coords.long() + 1  # -1 is a valid neighbour coordinate
    return (c[..., 0] * GRID + c[..., 1]) * GRID + c[..., 2]


class CellIndex:
    """Looks up cells by coordinate: position in the list, or N (one past the end) when the cell is empty."""
    def __init__(self, coords):
        self.n = len(coords)
        self.keys, self.order = cell_keys(coords).sort()

    def __call__(self, coords):
        k = cell_keys(coords)
        pos = torch.searchsorted(self.keys, k).clamp(max=self.n - 1)
        return torch.where(self.keys[pos] == k, self.order[pos], self.n)


class SparseConv3d(nn.Module):
    """3x3x3 convolution over the occupied cells; empty neighbours count as zero."""
    def __init__(self, dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_dim, 3, 3, 3, dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    @staticmethod
    def neighbours(coords):
        r = torch.arange(-1, 2, device=coords.device)
        offsets = torch.stack(torch.meshgrid(r, r, r, indexing='ij'), -1).reshape(27, 3)
        index = CellIndex(coords)
        return torch.stack([index(coords + o) for o in offsets])  # (27, N)

    def forward(self, x, neighbours):
        w = self.weight.flatten(1, 3).transpose(0, 1)  # (27, out, in)
        x = torch.cat([x, x.new_zeros(1, x.shape[1])])
        out = self.bias.expand(neighbours.shape[1], -1).clone()
        for k in range(27):
            out += F.linear(x[neighbours[k]], w[k])
        return out


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = LayerNorm32(dim, eps=1e-6)
        self.conv = SparseConv3d(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Linear(4 * dim, dim))

    def forward(self, x, neighbours):
        return x + self.mlp(self.norm(self.conv(x, neighbours)))


class UpBlock(nn.Module):
    """Splits each cell into 8 and keeps the children the surface passes through."""
    def __init__(self, dim, out_dim, predict):
        super().__init__()
        self.norm1 = LayerNorm32(dim, eps=1e-6)
        self.norm2 = LayerNorm32(out_dim, elementwise_affine=False, eps=1e-6)
        self.conv1, self.conv2 = SparseConv3d(dim, out_dim * 8), SparseConv3d(out_dim, out_dim)
        self.repeat = out_dim // (dim // 8)
        if predict:
            self.to_subdiv = nn.Linear(dim, 8)

    def forward(self, x, coords, neighbours, children=None):
        if children is None:
            children = self.to_subdiv(x) > 0
        parent, child = children.nonzero(as_tuple=True)
        h = self.conv1(F.silu(self.norm1(x)), neighbours)
        h = h.unflatten(1, (8, -1))[parent, child]
        x = x.unflatten(1, (8, -1))[parent, child]
        coords = coords[parent] * 2 + torch.stack([child % 2, child // 2 % 2, child // 4], -1)
        neighbours = SparseConv3d.neighbours(coords)
        h = self.conv2(F.silu(self.norm2(h)), neighbours)
        return h + x.repeat_interleave(self.repeat, dim=1), coords, neighbours, children


class SparseDecoder(nn.Module):
    def __init__(self, model_channels, latent_channels, num_blocks, out_channels=7, pred_subdiv=True, **_):
        super().__init__()
        self.from_latent = nn.Linear(latent_channels, model_channels[0])
        self.output_layer = nn.Linear(model_channels[-1], out_channels)
        self.blocks = nn.ModuleList()
        for i, (ch, n) in enumerate(zip(model_channels, num_blocks)):
            level = nn.ModuleList(ConvNeXtBlock(ch) for _ in range(n))
            if i < len(num_blocks) - 1:
                level.append(UpBlock(ch, model_channels[i + 1], pred_subdiv))
            self.blocks.append(level)

    def forward(self, latent, coords, guide=None):
        """Returns (features, coords, children kept at each level); `guide`: the levels of another decoder."""
        dtype = self.blocks[0][0].mlp[0].weight.dtype
        h = self.from_latent(latent.to(self.from_latent.weight.dtype)).to(dtype)
        neighbours = SparseConv3d.neighbours(coords)
        kept = []
        for i, level in enumerate(self.blocks):
            for block in level:
                if isinstance(block, UpBlock):
                    h, coords, neighbours, children = block(h, coords, neighbours, guide[i] if guide else None)
                    kept.append(children)
                else:
                    h = block(h, neighbours)
        h = F.layer_norm(h.float(), h.shape[-1:])
        return self.output_layer(h.to(self.output_layer.weight.dtype)).float(), coords, kept


# ---------------------------------------------------------------- mesh
def dual_grid_mesh(coords, features, resolution):
    """Decoder output -> (vertices in [-0.5, 0.5]^3, triangles). One vertex per voxel; every grid edge the surface
    crosses joins the four voxels around it into a quad."""
    vertices = (coords.float() + 2 * torch.sigmoid(features[:, :3]) - 0.5) / resolution - 0.5
    crossed, weight = features[:, 3:6] > 0, F.softplus(features[:, 6])
    around = torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
                           [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
                           [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]], device=coords.device)
    quads = CellIndex(coords)((coords[:, None, None] + around)[crossed])
    quads = quads[(quads < len(coords)).all(1)]
    w = weight[quads]
    split = torch.where((w[:, 0] * w[:, 2] > w[:, 1] * w[:, 3])[:, None],
                        quads[:, [0, 1, 2, 0, 2, 3]], quads[:, [0, 1, 3, 3, 1, 2]])
    return vertices, split.reshape(-1, 3)


# ---------------------------------------------------------------- pipeline
def _load(cls, repo, name, device, dtype):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    args = json.loads(Path(hf_hub_download(repo, name + '.json')).read_text())['args']
    with torch.device('meta'):
        model = cls(**args)
    state = load_file(hf_hub_download(repo, name + '.safetensors'), device=str(device))
    state.pop('rope_phases', None)  # derived, computed here
    # only the blocks run in half precision, as in the original
    state = {k: v.to(dtype if k.startswith('blocks.') else torch.float32) for k, v in state.items()}
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False)


def _sample(model, noise, cond, phases, steps=12, guidance=1.0, rescale=0.0, interval=(0.6, 1.0), shift=3.0,
            concat=None, progress=None):
    """Euler integration of the flow with classifier-free guidance inside `interval`."""
    t_seq = np.linspace(1, 0, steps + 1)
    t_seq = (shift * t_seq / (1 + (shift - 1) * t_seq)).tolist()
    sigma_min = 1e-5
    run = lambda x, t, c: model(x if concat is None else torch.cat([x, concat], -1), 1000 * t, c, phases)
    x = noise
    for i, (t, t_next) in enumerate(zip(t_seq[:-1], t_seq[1:])):
        v = run(x, t, cond)
        if guidance != 1 and interval[0] <= t <= interval[1]:
            positive = v
            v = guidance * positive + (1 - guidance) * run(x, t, torch.zeros_like(cond))
            sigma = sigma_min + (1 - sigma_min) * t
            x0, x0_pos = ((1 - sigma_min) * x - sigma * p for p in (v, positive))
            x0 = x0 * (rescale * x0_pos.std() / x0.std() + 1 - rescale)
            v = ((1 - sigma_min) * x - x0) / sigma
        x = x - (t - t_next) * v
        if progress:
            progress((i + 1) / steps)
    return x


def crop_to_object(image):
    """RGBA picture -> square RGB picture filled by the object, on black (what the model was trained on)."""
    from PIL import Image
    alpha = np.asarray(image)[..., 3]
    ys, xs = np.nonzero(alpha > 0.8 * 255)
    if len(xs) == 0:
        raise ValueError('no object found in the picture')
    size = int(max(np.ptp(xs), np.ptp(ys)))
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    box = (cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2)
    a = np.asarray(image.crop(tuple(int(v) for v in box)), dtype=np.float32) / 255
    return Image.fromarray((a[..., :3] * a[..., 3:] * 255).astype(np.uint8))


@torch.no_grad()
def image_features(image, device, size=512):
    """DINOv3 tokens (1 class, 4 register and 32 x 32 patch tokens) of an RGB picture."""
    import timm
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    model = timm.create_model('vit_large_patch16_dinov3', pretrained=False, num_classes=0, img_size=size)
    model.load_state_dict(load_file(hf_hub_download(REPO_DINO, 'model.safetensors')), strict=True)
    model.norm = nn.Identity()
    model = model.eval().to(device)
    from PIL import Image
    x = np.asarray(image.resize((size, size), Image.LANCZOS), dtype=np.float32) / 255
    x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    tokens = model.forward_features(torch.from_numpy(x).permute(2, 0, 1)[None].to(device))
    return F.layer_norm(tokens.float(), tokens.shape[-1:])[0]


@torch.no_grad()
def image_to_mesh(image, seed: int = 0, device: str = 'cuda', progress=None):
    """RGBA picture of one object (transparent background) -> (vertices (V, 3), triangles (T, 3), vertex colours
    (V, 3) sRGB 0..1), numpy arrays, z up. `progress(fraction)` is called along the way. Networks are loaded one at
    a time, so about 8 GB of GPU memory is enough."""
    from huggingface_hub import hf_hub_download
    tell = progress or (lambda f: None)
    config = json.loads(Path(hf_hub_download(REPO, 'pipeline.json')).read_text())['args']
    norm = {k: [torch.tensor(config[f'{k}_slat_normalization'][m], device=device) for m in ('mean', 'std')]
            for k in ('shape', 'tex')}

    def sampler(name):
        p = config[name + '_sampler']['params']
        return dict(steps=p['steps'], guidance=p['guidance_strength'], rescale=p['guidance_rescale'],
                    interval=p['guidance_interval'], shift=p['rescale_t'])

    gen = torch.Generator('cpu').manual_seed(seed)
    noise = lambda *shape: torch.randn(*shape, generator=gen).to(device)
    bf16, f16 = torch.bfloat16, torch.float16 if str(device).startswith('cuda') else torch.float32

    cond = image_features(crop_to_object(image), device)
    torch.cuda.empty_cache()
    tell(0.05)

    net = _load(FlowTransformer, REPO, FILES['structure'], device, bf16)
    r = net.resolution
    axis = torch.arange(r, device=device)
    cells = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
    z = _sample(net, noise(r ** 3, net.in_channels), cond, rope_phases(cells, net.head_dim),
                progress=lambda f: tell(0.05 + 0.25 * f), **sampler('sparse_structure'))
    net = _load(StructureDecoder, REPO_STRUCTURE_DECODER, FILE_STRUCTURE_DECODER, device, torch.float32)
    occupied = net(z.T.reshape(1, -1, r, r, r)) > 0  # 64^3
    coords = torch.argwhere(F.max_pool3d(occupied.float(), occupied.shape[2] // 32)[0, 0] > 0.5)
    if len(coords) == 0:
        raise ValueError('the 3D model came out empty')

    net = _load(FlowTransformer, REPO, FILES['shape'], device, bf16)
    phases = rope_phases(coords, net.head_dim)
    shape = _sample(net, noise(len(coords), net.in_channels), cond, phases,
                    progress=lambda f: tell(0.3 + 0.35 * f), **sampler('shape_slat'))
    net = _load(FlowTransformer, REPO, FILES['texture'], device, bf16)
    texture = _sample(net, noise(len(coords), net.out_channels), cond, phases, concat=shape,
                      progress=lambda f: tell(0.65 + 0.2 * f), **sampler('tex_slat'))
    del net
    torch.cuda.empty_cache()

    net = _load(SparseDecoder, REPO, FILES['shape_decoder'], device, f16)
    features, voxels, kept = net(shape * norm['shape'][1] + norm['shape'][0], coords)
    vertices, triangles = dual_grid_mesh(voxels, features, 512)
    tell(0.93)
    net = _load(SparseDecoder, REPO, FILES['texture_decoder'], device, f16)
    attributes, _, _ = net(texture * norm['tex'][1] + norm['tex'][0], coords, guide=kept)
    colors = (attributes[:, :3] * 0.5 + 0.5).clamp(0, 1)
    del net
    torch.cuda.empty_cache()
    tell(1.0)
    return vertices.cpu().numpy(), triangles.cpu().numpy(), colors.cpu().numpy()
