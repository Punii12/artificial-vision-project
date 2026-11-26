"""Pixelado = media por bloques (box filter, tema 2), implementado a mano con NumPy.

La app (anonymize/Pixelator.kt) hace lo mismo con dos cv2.resize: INTER_AREA para reducir
y INTER_NEAREST para ampliar. test_pixelate.py comprueba que los dos coinciden.
"""

import numpy as np

from anon import config
from anon.boxes import block_counts


def block_edges(n_pixels: int, n_blocks: int) -> np.ndarray:
    """Bordes de `n_blocks` bloques casi iguales sobre `n_pixels` píxeles: [0, ..., n_pixels]."""
    return (np.arange(n_blocks + 1) * n_pixels) // n_blocks


def pixelate(
    image: np.ndarray,
    rect,
    blocks: int = config.PIXELATE_BLOCKS,
    min_block: float = config.PIXELATE_MIN_BLOCK_PX,
) -> None:
    """Pixela EN SITIO la región rect = (left, top, right, bottom) de `image` (gris o color)."""
    left, top, right, bottom = rect
    roi = image[top:bottom, left:right]          # es una vista: escribir en roi modifica image
    h, w = roi.shape[:2]
    nx, ny = block_counts(w, h, blocks, min_block)
    xs = block_edges(w, nx)
    ys = block_edges(h, ny)

    # Suma de cada bloque: primero por franjas de filas y después por franjas de columnas.
    sums = np.add.reduceat(np.add.reduceat(roi.astype(np.float64), ys[:-1], axis=0), xs[:-1], axis=1)
    counts = np.outer(np.diff(ys), np.diff(xs))
    if roi.ndim == 3:
        counts = counts[..., None]
    means = np.rint(sums / counts).astype(image.dtype)

    # Cada bloque se rellena con su media.
    roi[:] = np.repeat(np.repeat(means, np.diff(ys), axis=0), np.diff(xs), axis=1)
