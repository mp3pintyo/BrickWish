"""
Mesh -> coloured, physically stable LEGO model of official parts, at most 20 studs long. Used by the text -> image -> 3D ->
bricks pipeline (brickwish.text3d) and for building training data from existing 3D models.

Pipeline (per object):
  1. load the mesh (glb/gltf/obj...), glTF Y-up -> Z-up, sample the surface densely *with colours* (texture or
     material colour),
  2. turn the object so its footprint follows the stud grid, scale so the longest side is `size` studs (a height counts less,
     since a brick is 1.2 studs high), divide it into cells of a stud by a stud by a plate, fill enclosed interiors,
  3. colour every cell: the object's own colours are grouped first and each group becomes one palette colour (shading
     does not turn into speckles), surface cells by majority vote, interior cells from the nearest surface cell,
  4. recognise what has parts of its own: wheels, roofs and windscreens, windows and lamps (brickwish.wheels, .roofs, .windows),
  5. lay out the rest in bricks and plates: largest parts first, one colour per part, joints not above each other, several
     randomized layouts (brickwish.layout),
  6. keep only what is connected to the ground, and check stability with the HiGHS physics model.

With `plates=False`, for the training data of the language models, steps 4 and 5 use rectangular bricks only.

  uv run python -m brickwish.mesh_to_bricks model.glb --out model.json
"""
import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from brickwish.data import Brick, BrickStructure
from brickwish.data.colors import KEYS, NONE, color_distance, object_colors, srgb_to_lab
from brickwish.models.compact import library_dimensions

W = 20
COLOR_KEYS = KEYS + [NONE]
NONE_IDX = len(KEYS)
BRICK_HEIGHT = 1.2  # height of a brick in stud pitches (9.6 mm / 8 mm)


# ---------------------------------------------------------------- mesh -> coloured points
def outside_mask(pts: np.ndarray, normals: np.ndarray, n: int = 96) -> np.ndarray:
    """Which surface samples can be seen from outside. Generated meshes have an inner shell right under the surface
    (1/128 of the object's size below it, facing either way) with meaningless colours. A sample counts if a step
    along its normal, or against it, leads into the open space around the object and no other surface lies just
    ahead in that direction."""
    from scipy.spatial import cKDTree
    size = max(np.ptp(pts, axis=0).max(), 1e-9)
    p = (pts - pts.min(0)) / size
    nrm = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    cell = lambda q: tuple(np.clip((q * (n - 1) + 6).astype(int), 0, n + 11).T)  # 6 empty cells around the object
    grid = np.zeros((n + 12,) * 3, bool)
    grid[cell(p)] = True
    # the open space must not leak inside through holes of the mesh: thicken the walls, flood, grow back
    reach = 4
    far = ndimage.distance_transform_edt(~grid) > reach
    lab, _ = ndimage.label(far)
    open_space = (ndimage.distance_transform_edt(lab != lab[0, 0, 0]) <= reach + 1) & ~grid
    front, back = (open_space[cell(p + sign * 1.8 / n * nrm)] for sign in (1, -1))
    visible = front | back
    one_way = np.flatnonzero(front ^ back)  # both: a thin plate, open on either side
    ahead = np.where(front[one_way, None], nrm[one_way], -nrm[one_way])
    tree = cKDTree(p)
    for dist in (3.5, 5.0, 8.0):  # in 1/512 of the size
        d, _ = tree.query(p[one_way] + ahead * dist / 512, distance_upper_bound=2.0 / 512, workers=-1)
        visible[one_way[np.isfinite(d)]] = False
    return visible


def sample_mesh(path: str, n_points: int = 400_000, seed: int = 0):
    """Surface samples (N, 3) and their sRGB colours; NaN where the mesh has no colour or the surface is hidden."""
    import trimesh
    scene = trimesh.load(path, force='scene')
    meshes = []  # (geometry, world transform); sampled untransformed, since copies can lose vertex colours
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        g = scene.geometry[geom_name]
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        meshes.append((g, np.asarray(transform, dtype=np.float64)))
    if not meshes:
        raise ValueError('no triangle geometry')
    areas = np.array([g.area * abs(np.linalg.det(t[:3, :3])) ** (2 / 3) for g, t in meshes])
    if not areas.sum() > 0:
        raise ValueError('zero surface area')
    pts, cols, normals = [], [], []
    rng = np.random.default_rng(seed)
    for (g, t), a in zip(meshes, areas):
        k = max(64, int(n_points * a / areas.sum()))
        p, fi, bary = trimesh.sample.sample_surface(g, k, return_barycentric=True, seed=rng)
        pts.append(p @ t[:3, :3].T + t[:3, 3])
        normals.append(g.face_normals[fi] @ t[:3, :3].T)
        cols.append(_sample_colors(g, fi, bary, linear=str(path).lower().endswith(('.glb', '.gltf'))))
    pts = np.concatenate(pts)
    cols = _hide_inside(pts, np.concatenate(normals), np.concatenate(cols))
    pts = pts[:, [0, 2, 1]] * np.array([1, -1, 1])  # glTF Y-up -> Z-up (right-handed)
    return pts, cols


def sample_arrays(vertices: np.ndarray, triangles: np.ndarray, colors: np.ndarray, n_points: int = 400_000,
                  seed: int = 0):
    """Like `sample_mesh` for a mesh in memory: Z-up vertices with sRGB colours 0..1."""
    rng = np.random.default_rng(seed)
    corner = np.asarray(vertices, dtype=np.float64)[triangles]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    total = np.cumsum(np.linalg.norm(normal, axis=1))
    if len(total) == 0 or not total[-1] > 0:
        raise ValueError('zero surface area')
    fi = np.searchsorted(total, rng.random(n_points) * total[-1], side='right').clip(max=len(total) - 1)
    a, b = np.sqrt(rng.random(n_points)), rng.random(n_points)
    weight = np.stack([1 - a, a * (1 - b), a * b], 1)[:, :, None]
    pts = (corner[fi] * weight).sum(1)
    cols = (np.asarray(colors, dtype=np.float64)[triangles[fi]] * weight).sum(1)
    return pts, _hide_inside(pts, normal[fi], cols)


def _hide_inside(pts, normals, cols):
    if np.isnan(cols).any(1).mean() > 0.5:  # (mostly) no colour information
        cols[:] = np.nan
    else:
        outside = outside_mask(pts, normals)
        if outside.mean() > 0.1:  # otherwise the normals are unusable: count every sample
            cols[~outside] = np.nan
    return cols


def _rgba01(c) -> np.ndarray | None:
    if c is None:
        return None
    c = np.asarray(c, dtype=np.float64).reshape(-1)
    if c.size < 3:
        return None
    return c / 255.0 if c.max() > 1.0 else c


def _lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _sample_colors(m, fi: np.ndarray, bary: np.ndarray, linear: bool = False) -> np.ndarray:
    """RGB (0..1) per sample: base colour texture x factor, vertex colours, face colours or the material colour;
    `linear`: vertex colours are linear light (glTF), not sRGB (PLY, OBJ);
    NaN where the mesh carries no colour information (trimesh's default grey is not a real colour)."""
    n = len(fi)
    v = m.visual
    kind = getattr(v, 'kind', None)
    if kind == 'texture' or hasattr(v, 'material'):
        mat = getattr(v, 'material', None)
        tex = getattr(mat, 'baseColorTexture', None) or getattr(mat, 'image', None)
        factor = _rgba01(getattr(mat, 'baseColorFactor', None))
        if factor is None and type(mat).__name__ == 'SimpleMaterial':
            factor = _rgba01(getattr(mat, 'diffuse', None))
        uv = getattr(v, 'uv', None)
        if tex is not None and uv is not None and len(uv) == len(m.vertices):
            img = np.asarray(tex.convert('RGB'), dtype=np.float64) / 255.0
            H, Wd = img.shape[:2]
            uvs = (uv[m.faces[fi]] * bary[:, :, None]).sum(1)
            uvs = uvs - np.floor(uvs)  # repeat wrapping
            px = np.clip((uvs[:, 0] * Wd).astype(int), 0, Wd - 1)
            py = np.clip(((1 - uvs[:, 1]) * H).astype(int), 0, H - 1)
            c = img[py, px]  # sRGB; glTF colour factors and vertex colours are linear
            return _srgb(_lin(c) * factor[:3]) if factor is not None else c
        va = getattr(v, 'vertex_attributes', None) or {}
        vc = va.get('color')
        if vc is not None and len(vc) == len(m.vertices):
            c = np.asarray(vc, dtype=np.float64)[:, :3]
            c = c / 255.0 if c.max() > 1 else c
            c = (c[m.faces[fi]] * bary[:, :, None]).sum(1)
            return _srgb(c * factor[:3] if factor is not None else c)
        if factor is not None:
            return np.tile(_srgb(factor[:3]), (n, 1))
        return np.full((n, 3), np.nan)
    if kind == 'vertex':
        c = np.asarray(v.vertex_colors, dtype=np.float64)[:, :3] / 255.0
        c = (c[m.faces[fi]] * bary[:, :, None]).sum(1)
        return _srgb(c) if linear else c
    if kind == 'face':
        return np.asarray(v.face_colors, dtype=np.float64)[fi, :3] / 255.0
    return np.full((n, 3), np.nan)


def image_foreground(image) -> np.ndarray:
    """(N, 3) sRGB pixels of the object on a plain background (alpha if the image has it, else everything that the
    background colour does not reach from the border)."""
    im = (image if isinstance(image, Image.Image) else Image.open(image)).convert('RGBA')
    im.thumbnail((512, 512))
    a = np.asarray(im, dtype=np.float64) / 255
    if a[..., 3].min() < 0.5:
        return a[a[..., 3] > 0.9][:, :3]
    rgb = a[..., :3]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    near = np.abs(rgb - np.median(border, 0)).max(-1) < 0.05
    lab, _ = ndimage.label(near)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    bg = np.isin(lab, edge[edge > 0])
    fg = ndimage.binary_erosion(~bg, iterations=3)
    return rgb[fg]


def match_image_tone(cols: np.ndarray, image_rgb: np.ndarray) -> np.ndarray:
    """Image-to-3D models return colours that are darker or lighter, and more or less saturated, than in the picture,
    by a different amount for each object. Fits one gamma and one saturation for the object, so that the colours of
    the mesh are distributed like the picture's."""
    known = ~np.isnan(cols).any(1)
    if known.sum() < 100 or len(image_rgb) < 100:
        return cols
    rng = np.random.default_rng(0)
    q = np.linspace(0.02, 0.98, 49)
    dirs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.float64)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    profile = lambda rgb: np.quantile(srgb_to_lab(rgb) @ dirs.T, q, axis=0)

    def adjust(rgb, gamma, saturation):
        c = np.clip(rgb, 0, 1) ** (1 / gamma)
        grey = c @ np.array([0.2126, 0.7152, 0.0722])
        return np.clip(grey[:, None] + (c - grey[:, None]) * saturation, 0, 1)

    src = cols[known][rng.integers(0, known.sum(), 5000)]
    ref = profile(image_rgb[rng.integers(0, len(image_rgb), 5000)])
    fits = [(np.abs(profile(adjust(src, g, sat)) - ref).mean(), g, sat)
            for g in np.geomspace(0.5, 2.6, 18) for sat in np.linspace(0.5, 1.2, 8)]
    _, g, sat = min(fits)
    return adjust(cols, g, sat)


# ---------------------------------------------------------------- points -> coloured voxels
def align_to_grid(pts: np.ndarray) -> np.ndarray:
    """Turns the points around the vertical axis (at most 45 degrees) so that the smallest bounding rectangle of the
    footprint follows the stud grid: a wall at 10 degrees would become a staircase."""
    q = pts[::max(1, len(pts) // 20_000), :2]
    best, best_a = None, 0.0
    for deg in range(-45, 45):
        a = np.radians(deg)
        r = q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        ext = np.ptp(np.percentile(r, [0.5, 99.5], axis=0), axis=0)
        v = ext[0] * ext[1] * (1 + 0.02 * abs(a))  # on a tie (round objects) stay as it was
        if best is None or v < best:
            best, best_a = v, a
    c, s = np.cos(best_a), np.sin(best_a)
    return np.c_[pts[:, :2] @ np.array([[c, s], [-s, c]]), pts[:, 2]]


def voxelize(pts: np.ndarray, cols: np.ndarray, size: int = 18, prompt: str = '', picture: np.ndarray | None = None,
             description: str = '', layers: int = 1):
    """Returns (occ: bool[W,W,W], color: int[W,W,W]): palette index per occupied voxel, NONE_IDX when the object
    has (mostly) no colour information, -1 where empty. `layers`: 3 gives the shape in plates, bool[W,W,3W]; the colours
    are still those of whole bricks, repeated."""
    lo, hi = pts.min(0), pts.max(0)
    ext = (hi - lo).max()
    if ext <= 0:
        raise ValueError('degenerate mesh')
    scale = (size - 1e-3) / ext
    v = (pts - lo) * scale
    dims = np.floor((hi - lo) * scale).astype(int) + 1
    off = np.array([(W - dims[0]) // 2, (W - dims[1]) // 2, 0])
    idx = np.floor(v).astype(int) + off
    idx = np.clip(idx, 0, W - 1)
    surf = np.zeros((W, W, W * layers), bool)
    surf[idx[:, 0], idx[:, 1], np.clip(np.floor(v[:, 2] * layers).astype(int), 0, W * layers - 1)] = True
    shape = ndimage.binary_fill_holes(surf)
    occ = shape.reshape(W, W, W, layers).any(3)
    known = ~np.isnan(cols).any(1)
    if not known.any():  # no usable colours: a colourless structure, like the original data
        return shape, np.where(shape, NONE_IDX, -1)
    # colour vote per surface voxel (samples without colour do not vote)
    pal = object_colors(cols[known], prompt, picture, description)
    flat = np.ravel_multi_index(idx[known].T, (W, W, W))
    counts = np.zeros((W * W * W, len(KEYS)), np.int32)
    np.add.at(counts, (flat, pal), 1)
    color = np.full(W * W * W, -1)
    has = counts.sum(1) > 0
    # eyes, noses and lamps are about one voxel large and would lose every vote against the colour around them:
    # colours that are rare on the object, and unlike its main colour, count more
    share = counts.sum(0) / counts.sum()
    accent = (share < 0.06) & (color_distance(int(share.argmax())) > 40)
    color[has] = (counts[has] * np.where(accent, 2.5, 1)).argmax(1)
    # still smaller ones, or those on the edge of two voxels: a spot of at least a seventh of a voxel that won nothing
    # gets the voxel most of it is in
    enough = 0.15 * counts.sum() / has.sum()
    for k in np.flatnonzero(accent & (share > 0)):
        spot = pal == k
        fine = np.clip((v[known][spot] * 4).astype(int), 0, 4 * W - 1)
        grid = np.zeros((4 * W,) * 3, bool)
        grid[tuple(fine.T)] = True
        of_sample = ndimage.label(grid, np.ones((3, 3, 3)))[0][tuple(fine.T)]
        for part in range(1, of_sample.max() + 1):
            voxels, n = np.unique(flat[spot][of_sample == part], return_counts=True)
            if n.sum() >= enough and not (color[voxels] == k).any():
                color[voxels[n.argmax()]] = k
    color = color.reshape(W, W, W)
    # other voxels (interior, uncoloured surface): colour of the nearest coloured surface voxel
    _, (ix, iy, iz) = ndimage.distance_transform_edt(color < 0, return_indices=True)
    return shape, np.where(shape, np.repeat(color[ix, iy, iz], layers, 2), -1)


SPOTS = 0.8  # how much the place of the differently coloured spots counts in view_direction


def view_direction(pts: np.ndarray, cols: np.ndarray, cutout) -> float | None:
    """Azimuth (radians) from which the Z-up points look like the RGBA picture they were made from. The generator puts
    the front of the object at any of the four sides."""
    n = 64
    rgba = cutout.convert('RGBA').crop(cutout.getchannel('A').point(lambda a: 255 * (a > 127)).getbbox())
    side = max(rgba.size)
    square = Image.new('RGBA', (side, side))
    square.paste(rgba, ((side - rgba.width) // 2, (side - rgba.height) // 2))
    target = np.asarray(square.resize((n, n), Image.BOX), dtype=np.float64) / 255
    wanted = target[..., 3] > 0.5

    known = np.flatnonzero(~np.isnan(cols).any(1))
    if len(known) < 1000:
        return None
    pick = np.random.default_rng(0).choice(known, min(len(known), 50_000), replace=False)
    p, c = pts[pick] - (pts.min(0) + pts.max(0)) / 2, cols[pick]

    size = np.linalg.norm(np.ptp(p, 0))
    # The outline of a snowman or a guitar is the same from the back, and its eyes or strings are only a few pixels. So
    # where the spots of another colour are counts on its own, blurred, because they are never exactly in place.
    def spots(image, there):
        away = np.abs(image[there] - np.median(image[there], 0)).mean(1) if there.any() else 0
        found = np.zeros((n, n))
        found[there] = away > 0.2
        found = ndimage.gaussian_filter(found, 2)
        return found / (np.linalg.norm(found) or 1)

    spots_wanted = spots(target[..., :3], wanted)

    def error(azimuth, elevation, distance):
        a, e = np.radians(azimuth), np.radians(elevation)
        toward = p[:, 0] * np.cos(a) + p[:, 1] * np.sin(a)
        xy = np.c_[p[:, 1] * np.cos(a) - p[:, 0] * np.sin(a), toward * np.sin(e) - p[:, 2] * np.cos(e)]  # right, down
        near = toward * np.cos(e) + p[:, 2] * np.sin(e)
        xy /= (distance * size - near)[:, None]
        cell = ((xy - (xy.min(0) + xy.max(0)) / 2) / np.ptp(xy, 0).max() * (n - 1) + n / 2).astype(int).clip(0, n - 1)
        order = np.argsort(near)  # the nearest one is last
        seen = np.full((n, n, 3), np.nan)
        seen[cell[order, 1], cell[order, 0]] = c[order]
        there = ~np.isnan(seen[..., 0])
        both = there & wanted
        miss = (there ^ wanted).sum() + 2 * np.abs(seen[both] - target[both][:, :3]).mean(1).sum()
        return miss * (1 - SPOTS * (spots(seen, there) * spots_wanted).sum())

    coarse = sorted((error(a, e, d), a, e, d) for d in (1.2, 3) for e in (5, 25) for a in range(0, 360, 15))
    fine = ((error(a + da, e + de, d), a + da) for _, a, e, d in coarse[:8] for da in (-5, 0, 5) for de in (-8, 0, 8))
    return np.radians(min(fine)[1] % 360)


# ---------------------------------------------------------------- voxels -> bricks, for the language models
DIMS = library_dimensions()  # (h, w) footprints, both orientations


def _box_sums(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Sum of a over every h x w window: result[x, y] for windows starting at (x, y)."""
    c = np.pad(a.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]


def layout_layer(mask_color: np.ndarray, z: int, rng: random.Random, below: np.ndarray | None):
    """mask_color: int[W,W] palette index or -1 (empty). Greedy: largest bricks first, one colour per brick.
    `below`: int[W,W] brick id of the layer below (-1 empty); bricks bridging several bricks below are preferred."""
    free = mask_color >= 0
    out = []
    prefer_x = (z % 2 == 0)
    dims = sorted(DIMS, key=lambda d: (-(d[0] * d[1]), (d[0] < d[1]) == prefer_x, rng.random()))
    colors = [c for c in np.unique(mask_color) if c >= 0]
    for h, w in dims:
        if h > W or w > W:
            continue
        for c in colors:
            while True:
                ok = _box_sums(free & (mask_color == c), h, w) == h * w
                cand = np.argwhere(ok)
                if len(cand) == 0:
                    break
                if below is not None and len(cand) > 1:
                    # prefer positions whose footprint spans a seam of the layer below (interlocking)
                    scores = []
                    for x, y in cand[:256] if len(cand) > 256 else cand:
                        ids = below[x:x + h, y:y + w]
                        scores.append(len(np.unique(ids[ids >= 0])) + rng.random() * 0.5)
                    pool = cand[:256] if len(cand) > 256 else cand
                    x, y = pool[int(np.argmax(scores))]
                else:
                    x, y = cand[rng.randrange(len(cand))] if rng.random() < 0.3 else cand[0]
                free[x:x + h, y:y + w] = False
                out.append((h, w, int(x), int(y), int(c)))
    return out


def layout(occ: np.ndarray, color: np.ndarray, seed: int = 0):
    rng = random.Random(seed)
    bricks = []
    below = None
    for z in range(W):
        mc = np.where(occ[:, :, z], color[:, :, z], -1)
        if not (mc >= 0).any():
            below = None
            continue
        layer = layout_layer(mc, z, rng, below)
        ids = np.full((W, W), -1)
        for k, (h, w, x, y, c) in enumerate(layer):
            ids[x:x + h, y:y + w] = k
            bricks.append((h, w, x, y, z, c))
        below = ids
    return bricks


def keep_grounded(bricks):
    """Drops bricks not connected (through stud contacts) to a brick on the ground. Returns (kept, dropped_count)."""
    n = len(bricks)
    grid = np.full((W, W, W), -1)
    for k, (h, w, x, y, z, c) in enumerate(bricks):
        grid[x:x + h, y:y + w, z] = k
    adj = [set() for _ in range(n)]
    for k, (h, w, x, y, z, c) in enumerate(bricks):
        for zz in (z - 1, z + 1):
            if 0 <= zz < W:
                ids = grid[x:x + h, y:y + w, zz]
                adj[k].update(int(i) for i in np.unique(ids[ids >= 0]))
    seen = set(k for k, b in enumerate(bricks) if b[4] == 0)
    stack = list(seen)
    while stack:
        k = stack.pop()
        for j in adj[k]:
            if j not in seen:
                seen.add(j)
                stack.append(j)
    kept = [b for k, b in enumerate(bricks) if k in seen]
    return kept, n - len(kept)


def sort_dataset_order(bricks):
    """StableText2Brick order: by layer, then -x, then -y."""
    return sorted(bricks, key=lambda b: (b[4], -b[2], -b[3]))


def to_structure(bricks) -> BrickStructure:
    return BrickStructure([Brick(h=h, w=w, x=x, y=y, z=z) for h, w, x, y, z, _c in bricks])


def lay_bricks(occ, color, tries: int, max_drop: float, seed: int) -> dict | None:
    """The first stable layout of `tries`, else the first one that loses at most `max_drop` of the voxels, else None."""
    n_vox = int(occ.sum())
    best = None
    for t in range(tries):
        kept, _ = keep_grounded(layout(occ, color, seed=seed * 100 + t))
        vol = sum(h * w for h, w, *_ in kept)
        if not kept or (n_vox - vol) > max_drop * n_vox:
            continue
        kept = sort_dataset_order(kept)
        stable = to_structure(kept).is_stable()
        cand = dict(bricks=[(h, w, x, y, z, COLOR_KEYS[c]) for h, w, x, y, z, c in kept], stable=bool(stable),
                    n_dropped=n_vox - vol, voxels=n_vox)
        if stable:
            return cand
        best = best or cand
    return best


# ---------------------------------------------------------------- voxels -> official parts
def lay_parts(occ, color, kind: str, tries: int, max_drop: float, seed: int, wheels: bool) -> dict | None:
    """Cells of a plate's height -> model. `kind`: see brickwish.text3d.caption.KINDS; `wheels`: a vehicle gets real ones if
    they can be found. If it is not stable, its special parts are left out one after the other, then its inside is filled."""
    from brickwish.layout import build, even_undersides, fill_inside, tidy
    from brickwish.roofs import fit_roofs
    from brickwish.wheels import fit_wheels
    from brickwish.windows import find_glass, fit_windows
    occ = tidy(occ)
    _, near = ndimage.distance_transform_edt(color < 0, return_indices=True)
    color = color[tuple(near)]  # also for cells that are filled on the way
    best = None
    for shape, with_wheels, with_windows in itertools.product((occ, fill_inside(even_undersides(occ, color)[0])), (True, False), (True, False)):
        fitted = fit_wheels(shape, color) if wheels and with_wheels else None
        if with_wheels and not fitted:
            continue
        shape, colors, fixed, on = fitted or (*even_undersides(shape, color), [], [])
        taken, shown = np.zeros_like(occ), None
        for h, w, x, y, z, t, *_ in fixed:
            taken[x:x + h, y:y + w, z:z + t] = True
        glass = find_glass(shape, colors, kind) if with_windows else np.zeros_like(occ)
        shape, colors, slopes = fit_roofs(shape, colors, kind, taken, glass)
        for h, w, x, y, z, t, *_ in slopes:
            taken[x:x + h, y:y + w, z:z + t] = True
        frames = []
        if with_windows:
            shape, colors, frames, shown = fit_windows(shape, colors, glass, kind, taken)
        r = build(shape, colors, tries, max_drop, seed, [*fixed, *slopes, *frames], on, shown)
        if r and r['stable']:
            return r
        best = best or r
    return best


def mesh_to_bricks(mesh, size: int = 18, tries: int = 4, max_drop: float = 0.05, seed: int = 0,
                   prompt: str = '', image=None, description: str = '', wheels: bool = False, kind: str = '', plates: bool = True):
    """`mesh`: a file, or (Z-up vertices, triangles, sRGB vertex colours). `image`: the picture the mesh was made from, which decides the colours.
    `prompt`: colours named in it are preferred when a colour of the mesh is between two palette colours.
    `description`: the caption of the picture; its colours count as well, but less.
    `kind` of object, if known (brickwish.text3d.caption.KINDS): houses get roofs and windows, vehicles windscreens and, with `wheels`,
    real wheels.
    Returns dict(bricks=[(h, w, x, y, z, t, shape, color_key)], stable, n_dropped, voxels, wheels), see brickwish.layout, or raises
    ValueError. With `plates=False`: only rectangular bricks, (h, w, x, y, z, color_key) with z in bricks."""
    pts, cols = sample_arrays(*mesh, seed=seed) if isinstance(mesh, tuple) else sample_mesh(mesh, seed=seed)
    if image is not None and not isinstance(image, Image.Image):
        image = Image.open(image)
    picture = image_foreground(image) if image is not None else None
    if picture is not None and len(picture) >= 100:
        cols = match_image_tone(cols, picture)
    else:
        picture = None
    pts = align_to_grid(pts)
    # quarter turns: the viewer's starting camera (+x, -y) then sees the side the picture shows. Without a picture the
    # front is -y (glTF: +Z).
    azimuth = view_direction(pts, cols, image) if picture is not None and image.mode == 'RGBA' else None
    for _ in range(0 if azimuth is None else int(np.floor(np.degrees(azimuth) / 90)) % 4 + 1):
        pts = pts @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])  # 90 degrees clockwise, seen from above
    pts = pts / np.array([1, 1, BRICK_HEIGHT])
    occ, color = voxelize(pts, cols, size, prompt, picture, description, layers=3 if plates else 1)
    if int(occ.sum()) < 8:
        raise ValueError('too few voxels')
    best = (lay_parts(occ, color, kind, tries, max_drop, seed, wheels) if plates
            else lay_bricks(occ, color, tries, max_drop, seed))
    if best is None:
        raise ValueError('mostly disconnected from the ground')
    return best


def color_summary(bricks) -> list[tuple[str, float]]:
    """Palette colours by share of brick volume, largest first."""
    vol = Counter()
    for b in bricks:
        vol[b[-1]] += b[0] * b[1] * (b[5] if len(b) > 6 else 1)
    tot = sum(vol.values())
    return [(c, v / tot) for c, v in vol.most_common()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mesh')
    ap.add_argument('--size', type=int, default=18)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    r = mesh_to_bricks(args.mesh, args.size)
    print(len(r['bricks']), 'bricks, stable:', r['stable'], 'colours:', color_summary(r['bricks'])[:4])
    if args.out:
        Path(args.out).write_text(json.dumps(r), encoding='utf-8')


if __name__ == '__main__':
    main()
