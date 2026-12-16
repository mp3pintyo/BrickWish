"""Cuts the object out of a generated picture. The prompt asks for an object that floats in front of a plain
background of a colour the object does not have, so no extra network is needed: the background is everything that has
exactly the colour of the border (also between the legs of an animal), and what can be reached from there over smoothly
changing pixels of the same hue: a soft shadow, if the picture has one after all."""
import numpy as np
from PIL import Image
from scipy import ndimage


def _reach(seed: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """The connected parts of seed | allowed that contain a seed."""
    labels, _ = ndimage.label(seed | allowed)
    return np.isin(labels, np.unique(labels[seed]))


def cut_out(image: Image.Image) -> Image.Image:
    """RGB picture -> RGBA with a transparent background. Raises ValueError if the result is no single object."""
    rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 255
    h, w = rgb.shape[:2]
    scale = max(h, w) / 1024
    blur = ndimage.gaussian_filter(rgb, (scale, scale, 0))
    plain = np.median(np.concatenate([blur[0], blur[-1], blur[:, 0], blur[:, -1]]), 0)
    light = blur / plain.clip(0.2)  # 1: the background, the same value below 1 in all channels: its shadow
    step = np.sqrt(sum(ndimage.sobel(light, axis=a) ** 2 for a in (0, 1))).max(-1) / 8 * scale  # change per pixel
    if np.ptp(plain) > 0.15:  # a coloured background: nothing on the object is close to it, so cut up to the edge
        similar = (light.min(-1) > 0.4) & (np.ptp(light, axis=-1) < 0.22)
    else:  # white: a white object is told apart by the sharp step at its outline
        similar = (light.min(-1) > 0.5) & (np.ptp(light, axis=-1) < 0.08) & (step < 0.012)
    seed = ndimage.binary_opening(np.abs(light - 1).max(-1) < 0.03, iterations=max(1, round(3 * scale)))
    background = _reach(seed, similar)
    # the step itself is a few pixels wide: give its outer half back to the background
    background = ndimage.binary_dilation(background, iterations=max(1, round(2 * scale)))

    solid = ndimage.binary_opening(~background, iterations=max(1, round(3 * scale)))
    labels, n = ndimage.label(solid)
    if n == 0:
        raise ValueError('no object found in the picture')
    area = ndimage.sum_labels(solid, labels, np.arange(1, n + 1))
    solid = np.isin(labels, 1 + np.flatnonzero(area > 0.02 * area.max()))  # drop specks
    share = solid.mean()
    if not 0.01 < share < 0.95:
        raise ValueError(f'the object fills {share:.0%} of the picture')
    out = image.convert('RGBA')
    alpha = ndimage.gaussian_filter(solid.astype(np.float32), 0.8)
    out.putalpha(Image.fromarray((alpha * 255).astype(np.uint8)))
    return out
