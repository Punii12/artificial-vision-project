"""CenterNet ("Objects as Points", Zhou et al., 2019), lo justo para matrículas: cada objeto es el centro de su caja.

La red (lab/train/plate_cnn.py) predice en una rejilla de paso `stride` (8 px):
- heatmap (1 canal, 0–1): cómo de probable es que en esa celda esté el centro de una matrícula;
- size (2 canales): log(ancho / stride) y log(alto / stride) de la caja;
- offset (2 canales): dónde cae el centro dentro de su celda (0–1), para no perder precisión al reducir.

Aquí, en NumPy, lo que no es la red:
- make_targets: los mapas objetivo para entrenar. Cada matrícula deja en el heatmap una gaussiana elíptica
  (alargada como ella) con valor 1 en la celda de su centro; size y offset solo cuentan en esa celda.
- decode: de la salida de la red a cajas. Un centro es un máximo local (3×3) del heatmap por encima del
  umbral, así que no hace falta NMS. Su gemelo en la app es CenterNet.kt (mismos casos de test).
"""

import numpy as np

from anon.morphology import dilate_rect

GAUSS_ALPHA = 0.54        # σ = α · lado / 6, como TTFNet: la gaussiana ocupa una parte de la caja
MIN_SIGMA = 0.3           # en celdas: que una matrícula diminuta no deje un pico de una sola celda sin forma


def make_targets(boxes, out_w: int, out_h: int, stride: int):
    """Mapas objetivo para una imagen. `boxes`: cajas (x, y, w, h) en píxeles de la imagen de entrada.
    Devuelve heatmap (out_h × out_w), size (2 × out_h × out_w), offset (2 × out_h × out_w) y mask (out_h × out_w)."""
    heat = np.zeros((out_h, out_w), np.float32)
    size = np.zeros((2, out_h, out_w), np.float32)
    offset = np.zeros((2, out_h, out_w), np.float32)
    mask = np.zeros((out_h, out_w), bool)
    ys, xs = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    for x, y, w, h in boxes:
        if w <= 0 or h <= 0:
            continue
        cx, cy = (x + w / 2) / stride, (y + h / 2) / stride          # centro, en celdas
        ix, iy = int(np.floor(cx)), int(np.floor(cy))
        if not (0 <= ix < out_w and 0 <= iy < out_h):
            continue
        sx = max(GAUSS_ALPHA * (w / stride) / 6, MIN_SIGMA)
        sy = max(GAUSS_ALPHA * (h / stride) / 6, MIN_SIGMA)
        g = np.exp(-((xs - ix) ** 2 / (2 * sx * sx) + (ys - iy) ** 2 / (2 * sy * sy)))
        heat = np.maximum(heat, g)                                    # varias matrículas: la mayor
        heat[iy, ix] = 1.0
        size[:, iy, ix] = np.log(w / stride), np.log(h / stride)
        offset[:, iy, ix] = cx - ix, cy - iy
        mask[iy, ix] = True
    return heat, size, offset, mask


def decode(heat: np.ndarray, size: np.ndarray, offset: np.ndarray, stride: int, threshold: float,
           max_detections: int = 50):
    """Cajas (x, y, w, h) en píxeles de la entrada y su puntuación, de mayor a menor.
    `heat`: out_h × out_w; `size` y `offset`: 2 × out_h × out_w. Un centro es un máximo local en 3×3."""
    peaks = (heat >= dilate_rect(heat, 3, 3)) & (heat >= threshold)
    ys, xs = np.nonzero(peaks)
    order = np.argsort(-heat[ys, xs], kind="stable")[:max_detections]
    out = []
    for i in order:
        y, x = ys[i], xs[i]
        cx, cy = (x + offset[0, y, x]) * stride, (y + offset[1, y, x]) * stride
        w, h = np.exp(size[0, y, x]) * stride, np.exp(size[1, y, x]) * stride
        out.append(((float(cx - w / 2), float(cy - h / 2), float(w), float(h)), float(heat[y, x])))
    return out
