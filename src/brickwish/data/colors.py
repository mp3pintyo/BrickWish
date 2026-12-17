"""
Brick colour palette shared by data generation, the colour-aware brick language, the web UI and LDraw export.

Each colour is a real LEGO colour with its LDraw code (LDConfig.ldr) and sRGB value. ``NONE`` marks a brick whose
colour is unknown (the original StableText2Brick data has no colours).
"""
import numpy as np

# key, LDraw code, sRGB hex, English name, Hungarian name
PALETTE = [
    ('black', 0, '#1B2A34', 'black', 'fekete'),
    ('blue', 1, '#0055BF', 'blue', 'kék'),
    ('green', 2, '#237841', 'green', 'zöld'),
    ('red', 4, '#C91A09', 'red', 'piros'),
    ('yellow', 14, '#F2CD37', 'yellow', 'sárga'),
    ('white', 15, '#F4F4F4', 'white', 'fehér'),
    ('tan', 19, '#E4CD9E', 'tan', 'drapp'),
    ('orange', 25, '#FE8A18', 'orange', 'narancssárga'),
    ('brown', 70, '#582A12', 'brown', 'barna'),
    ('light_gray', 71, '#A0A5A9', 'light gray', 'világosszürke'),
    ('dark_gray', 72, '#6C6E68', 'dark gray', 'sötétszürke'),
    ('lime', 27, '#BBE90B', 'lime', 'világoszöld'),
    ('dark_tan', 28, '#958A73', 'dark tan', 'sötétdrapp'),
    ('dark_green', 288, '#184632', 'dark green', 'sötétzöld'),
    ('dark_red', 320, '#720E0F', 'dark red', 'bordó'),
    ('dark_blue', 272, '#0A3463', 'dark blue', 'sötétkék'),
    ('pink', 29, '#E4ADC8', 'pink', 'rózsaszín'),
    ('medium_blue', 73, '#5A93DB', 'light blue', 'világoskék'),
    ('purple', 85, '#5F2683', 'purple', 'lila'),  # Dark Purple: LEGO stopped making the older Purple (22) in 2005
    # the browns of wood and fur: without them a horse became orange, because 'brown' is very dark
    ('dark_orange', 484, '#91501C', 'dark orange', 'rozsdabarna'),
    ('medium_nougat', 84, '#AA7D55', 'medium nougat', 'világosbarna'),
    ('magenta', 26, '#923978', 'magenta', 'bíborlila'),
]
# Glass. Never matched with the colours of a picture, only given to windows and lamps. The last two hex digits are the opacity.
TRANSPARENT = [
    ('trans_light_blue', 41, '#AEEFEC99', 'transparent light blue', 'átlátszó világoskék'),
    ('trans_clear', 47, '#E8F0F280', 'transparent', 'átlátszó'),
    ('trans_yellow', 46, '#F5CD2FB0', 'transparent yellow', 'átlátszó sárga'),
    ('trans_orange', 57, '#F08F1CB0', 'transparent orange', 'átlátszó narancssárga'),
    ('trans_red', 36, '#C91A09B0', 'transparent red', 'átlátszó piros'),
]
KEYS = [p[0] for p in PALETTE]
TRANS_KEYS = [p[0] for p in TRANSPARENT]
MODEL_KEYS = KEYS[:19]  # the colours the language models have a token for
BROWNS = {'brown', 'dark_orange', 'medium_nougat'}  # what "brown" means in a request
LDRAW_CODE = {p[0]: p[1] for p in PALETTE + TRANSPARENT}
HEX = {p[0]: p[2] for p in PALETTE + TRANSPARENT}
NAME_EN = {p[0]: p[3] for p in PALETTE + TRANSPARENT}
NAME_HU = {p[0]: p[4] for p in PALETTE + TRANSPARENT}
# number and name of the colour in the BrickLink catalogue (https://v2.bricklink.com/en-us/catalog/color-guide)
BRICKLINK = {
    'black': (11, 'Black'), 'blue': (7, 'Blue'), 'green': (6, 'Green'), 'red': (5, 'Red'), 'yellow': (3, 'Yellow'),
    'white': (1, 'White'), 'tan': (2, 'Tan'), 'orange': (4, 'Orange'), 'brown': (88, 'Reddish Brown'),
    'light_gray': (86, 'Light Bluish Gray'), 'dark_gray': (85, 'Dark Bluish Gray'), 'lime': (34, 'Lime'),
    'dark_tan': (69, 'Dark Tan'), 'dark_green': (80, 'Dark Green'), 'dark_red': (59, 'Dark Red'),
    'dark_blue': (63, 'Dark Blue'), 'pink': (104, 'Bright Pink'), 'medium_blue': (42, 'Medium Blue'),
    'purple': (89, 'Dark Purple'), 'dark_orange': (68, 'Dark Orange'), 'medium_nougat': (150, 'Medium Nougat'),
    'magenta': (71, 'Magenta'), 'trans_light_blue': (15, 'Trans-Light Blue'), 'trans_clear': (12, 'Trans-Clear'),
    'trans_yellow': (19, 'Trans-Yellow'), 'trans_orange': (98, 'Trans-Orange'), 'trans_red': (17, 'Trans-Red'),
}
NONE = 'none'
DEFAULT_LDRAW_CODE = 14  # yellow, for bricks without a colour


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb: (..., 3) in 0..1 sRGB -> CIE L*a*b* (D65)."""
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


_PAL_RGB = np.array([[int(p[2][i:i + 2], 16) / 255 for i in (1, 3, 5)] for p in PALETTE])
_PAL_LAB = srgb_to_lab(_PAL_RGB)


def nearest_colors(rgb: np.ndarray) -> np.ndarray:
    """rgb: (N, 3) floats in 0..1 -> (N,) palette indices (nearest in L*a*b*)."""
    lab = srgb_to_lab(np.clip(np.asarray(rgb, dtype=np.float64), 0, 1))
    d = ((lab[:, None, :] - _PAL_LAB[None, :, :]) ** 2).sum(-1)
    return d.argmin(1)


def model_key(key: str) -> str:
    """The language models' colour for a palette colour."""
    return key if key in MODEL_KEYS or key == NONE else 'brown'


def color_distance(index: int) -> np.ndarray:
    """Distance of every palette colour from the given one in L*a*b*."""
    return np.linalg.norm(_PAL_LAB - _PAL_LAB[index], axis=1)


_LAB_WEIGHT = np.array([0.6, 1, 1])  # lightness counts less than hue: shading changes mostly lightness


def _color_groups(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Groups the (N, 3) L*a*b* colours of one object into its materials. Returns (centers, group of each center,
    group of each colour); centers are in weighted L*a*b*."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.cluster.vq import kmeans2
    x = lab * _LAB_WEIGHT
    sub = x[np.random.default_rng(0).choice(len(x), min(len(x), 20_000), replace=False)]
    centers = np.unique(sub.round(3), axis=0)
    if len(centers) > 12:
        centers, _ = kmeans2(sub, 12, seed=0, minit='++')
        centers = centers[~np.isnan(centers).any(1)]
    groups = np.ones(len(centers), dtype=int)
    if len(centers) > 1:
        i, j = np.triu_indices(len(centers), 1)
        dist = np.linalg.norm(centers[i] - centers[j], axis=1)
        chroma, hue = np.hypot(centers[:, 1], centers[:, 2]), np.arctan2(centers[:, 2], centers[:, 1])
        turn = np.abs(np.angle(np.exp(1j * (hue[i] - hue[j]))))
        # the same hue, somewhat darker: the shaded side of the same part
        shade = (np.minimum(chroma[i], chroma[j]) > 15) & (turn < 0.2) & (np.abs(centers[i] - centers[j])[:, 0] < 15)
        groups = fcluster(linkage(np.where(shade, dist * 0.5, dist), 'average'), 11, 'distance')
    return centers, groups, groups[((x[:, None] - centers[None]) ** 2).sum(-1).argmin(1)]


def object_colors(rgb: np.ndarray, prompt: str = '', reference: np.ndarray | None = None,
                  description: str = '') -> np.ndarray:
    """rgb: (N, 3) surface samples of one object -> (N,) palette indices. Similar colours are grouped before they are
    matched with the palette, so light and shadow on one part do not become two brick colours; colours the prompt
    names win when a group lies between two palette colours.
    `reference`: (M, 3) pixels of the picture the object was made from. The brick colours then come from the picture:
    every colour group of the object takes the most similar group of the picture.
    `description`: a longer text about the object; the colours it names win a little less easily."""
    to_lab = lambda c: srgb_to_lab(np.clip(np.asarray(c, dtype=np.float64), 0, 1))
    asked, described = set(prompt_colors(prompt)), set(prompt_colors(description))
    if 'brown' in asked:
        asked |= BROWNS
    named = np.array([0.6 if k in asked else 0.8 if k in described else 1.0 for k in KEYS])

    def brick_colors(lab, of_sample):
        brick = {}
        for g in np.unique(of_sample):
            part = lab[of_sample == g]
            part = part[part[:, 0] >= np.median(part[:, 0])]  # the lit side shows the colour of the material
            # pictures and textures are paler than the plastic: compare with a little more saturation
            m = np.median(part, 0) * np.array([1, 1.25, 1.25])
            brick[g] = (np.sqrt((((m - _PAL_LAB) * _LAB_WEIGHT) ** 2).sum(-1)) * named).argmin()
        return brick

    lab = to_lab(rgb)
    _, _, of_sample = _color_groups(lab)
    if reference is None:
        brick = brick_colors(lab, of_sample)
    else:
        ref = to_lab(reference)
        centers, groups, of_ref = _color_groups(ref)
        ref_brick = brick_colors(ref, of_ref)
        brick = {}
        for g in np.unique(of_sample):
            m = np.median(lab[of_sample == g], 0) * _LAB_WEIGHT
            order = groups[np.argsort(((centers - m) ** 2).sum(-1))]
            brick[g] = next(ref_brick[k] for k in order if k in ref_brick)
    out = np.zeros(len(lab), dtype=int)
    for g, c in brick.items():
        out[of_sample == g] = c
    return out


# Words that name a colour in a prompt (English and Hungarian; Hungarian words are matched as prefixes, so
# inflected forms such as "sárgával", "barnát", "pirosas" count as well).
_COLOR_WORDS_EN = {
    'black': 'black', 'blue': 'blue', 'green': 'green', 'red': 'red', 'yellow': 'yellow', 'white': 'white',
    'tan': 'tan', 'beige': 'tan', 'orange': 'orange', 'brown': 'brown', 'wooden': 'brown', 'gray': 'light_gray',
    'grey': 'light_gray', 'silver': 'light_gray', 'lime': 'lime', 'pink': 'pink', 'purple': 'purple',
    'violet': 'purple', 'gold': 'yellow', 'golden': 'yellow', 'navy': 'dark_blue', 'maroon': 'dark_red',
    'crimson': 'dark_red', 'cream': 'tan',
}
_COLOR_WORDS_HU = {
    'fekete': 'black', 'kék': 'blue', 'zöld': 'green', 'piros': 'red', 'vörös': 'red', 'sárga': 'yellow',
    'fehér': 'white', 'drapp': 'tan', 'bézs': 'tan', 'narancs': 'orange', 'barna': 'brown', 'szürke': 'light_gray',
    'ezüst': 'light_gray', 'rózsaszín': 'pink', 'lila': 'purple', 'arany': 'yellow', 'bordó': 'dark_red',
    'sötétkék': 'dark_blue', 'világoskék': 'medium_blue', 'sötétzöld': 'dark_green', 'világoszöld': 'lime',
    'sötétszürke': 'dark_gray', 'világosszürke': 'light_gray', 'krémszín': 'tan',
}


def prompt_colors(text: str) -> list[str]:
    """Palette keys of the colours a prompt asks for, in order of appearance (empty: no colour requested)."""
    import re
    t = ' ' + text.lower() + ' '
    found = []
    for m in re.finditer(r"[a-záéíóöőúüű]+", t):
        w = m.group(0)
        key = _COLOR_WORDS_EN.get(w)
        if key is None:
            for hu, k in _COLOR_WORDS_HU.items():
                if w.startswith(hu) and not (hu == 'arany' and w.startswith('arány')):
                    key = k
                    break
        if key and key not in found:
            found.append(key)
    return found
