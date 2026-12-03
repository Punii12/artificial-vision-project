"""HOG (histogramas de gradientes orientados, tema 5) a mano con NumPy.

Equivale a cv2.HOGDescriptor(win, block, stride, cell, nbins).compute(ventana) con los valores por defecto
(gradiente sin signo, sin corrección gamma, ventana gaussiana σ = (bw + bh) / 8, L2-Hys 0,2), y
test_hog.py lo comprueba. El SVM se entrena con estos descriptores y la app los evalúa con el HOGDescriptor
de OpenCV (setSVMDetector), así que tienen que coincidir.

Para cada ventana:
1. Gradiente con [−1, 0, 1] en x y en y (en el borde, la imagen se refleja sin repetir el píxel del borde).
   Módulo y orientación sin signo (0–180°).
2. Cada píxel vota con su módulo a los 2 bins de orientación más cercanos (los bins están centrados en
   10°, 30°, …, 170°), repartido linealmente.
3. Bloques de 2×2 celdas que se solapan (paso de una celda). Dentro de un bloque, cada voto se pondera con una
   gaussiana centrada en el bloque y se reparte entre las 4 celdas por interpolación bilineal (con la
   orientación, trilineal). Lo que caería en celdas de fuera del bloque se pierde.
4. Cada bloque se normaliza con L2-Hys: L2, recorte a 0,2 y otra vez L2 (con las constantes de OpenCV).
5. El descriptor son los bloques uno tras otro, en el orden de OpenCV: por columnas (primero bajando en y),
   y dentro de cada bloque, las celdas también por columnas.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HogParams:
    win: tuple = (112, 24)      # ancho, alto de la ventana
    block: tuple = (16, 16)
    stride: tuple = (8, 8)
    cell: tuple = (8, 8)
    nbins: int = 9
    l2hys: float = 0.2

    @property
    def win_sigma(self) -> float:
        """El σ por defecto de OpenCV para la gaussiana de cada bloque."""
        return (self.block[0] + self.block[1]) / 8.0

    @property
    def blocks(self) -> tuple:
        """Número de bloques en x y en y."""
        return ((self.win[0] - self.block[0]) // self.stride[0] + 1,
                (self.win[1] - self.block[1]) // self.stride[1] + 1)

    @property
    def cells_per_block(self) -> tuple:
        return self.block[0] // self.cell[0], self.block[1] // self.cell[1]

    @property
    def size(self) -> int:
        """Longitud del descriptor."""
        bx, by = self.blocks
        cx, cy = self.cells_per_block
        return bx * by * cx * cy * self.nbins

    def cv2_args(self) -> tuple:
        """Argumentos para cv2.HOGDescriptor (y su gemelo en la app)."""
        return self.win, self.block, self.stride, self.cell, self.nbins


PLATE = HogParams((112, 24))          # matrículas (CLAUDE.md §5.3)
FACE = HogParams((64, 64))            # caras, para el 4b


def orientation_votes(windows: np.ndarray, nbins: int) -> np.ndarray:
    """Votos de orientación de cada píxel: matriz N × H × W × nbins (float32), con el módulo del gradiente
    repartido entre los 2 bins más cercanos a su orientación sin signo."""
    img = windows.astype(np.float32)
    padded = np.pad(img, ((0, 0), (1, 1), (1, 1)), mode="reflect")       # BORDER_REFLECT_101
    dx = padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2]
    dy = padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1]
    mag = np.sqrt(dx * dx + dy * dy)
    angle = np.mod(np.arctan2(dy, dx), 2 * np.pi).astype(np.float32)    # [0, 2π), como cv2.cartToPolar
    a = angle * np.float32(nbins / np.pi) - np.float32(0.5)             # en unidades de bin; sin signo: 0–180°
    b0 = np.floor(a)
    frac = a - b0
    b0 = b0.astype(np.int64) % nbins
    b1 = (b0 + 1) % nbins
    votes = np.zeros(windows.shape + (nbins,), np.float32)
    n, h, w = np.indices(windows.shape)
    np.add.at(votes, (n, h, w, b0), mag * (1 - frac))
    np.add.at(votes, (n, h, w, b1), mag * frac)
    return votes


def block_weights(p: HogParams) -> np.ndarray:
    """Peso de cada píxel de un bloque hacia cada una de sus celdas: bh × bw × celdas_x × celdas_y.
    Gaussiana centrada en el bloque × interpolación bilineal entre centros de celda."""
    bw, bh = p.block
    cw, ch = p.cell
    ncx, ncy = p.cells_per_block
    i = np.arange(bh, dtype=np.float32)[:, None]
    j = np.arange(bw, dtype=np.float32)[None, :]
    scale = np.float32(1.0 / (2 * p.win_sigma ** 2))
    gauss = np.exp(-((i - bh * 0.5) ** 2 + (j - bw * 0.5) ** 2) * scale)
    # Posición del píxel en unidades de celda, respecto al centro de la primera celda.
    cell_x = (np.arange(bw, dtype=np.float32) + 0.5) / cw - 0.5
    cell_y = (np.arange(bh, dtype=np.float32) + 0.5) / ch - 0.5
    wx = np.maximum(0, 1 - np.abs(cell_x[:, None] - np.arange(ncx)))      # bw × ncx
    wy = np.maximum(0, 1 - np.abs(cell_y[:, None] - np.arange(ncy)))      # bh × ncy
    return (gauss[:, :, None, None] * wy[:, None, None, :] * wx[None, :, :, None]).astype(np.float32)


def l2hys(hist: np.ndarray, threshold: float) -> np.ndarray:
    """L2-Hys de OpenCV sobre la última dimensión: 1/(‖v‖ + 0,1·n), recorte, y 1/(‖v‖ + 1e-3)."""
    n = hist.shape[-1]
    v = hist / (np.sqrt((hist * hist).sum(-1, keepdims=True)) + np.float32(0.1 * n))
    v = np.minimum(v, np.float32(threshold))
    return v / (np.sqrt((v * v).sum(-1, keepdims=True)) + np.float32(1e-3))


def hog(windows: np.ndarray, p: HogParams = PLATE) -> np.ndarray:
    """Descriptores HOG de ventanas en gris: (N, alto, ancho) → (N, p.size) en float32.
    Acepta también una sola ventana (alto, ancho) → (p.size,)."""
    single = windows.ndim == 2
    if single:
        windows = windows[None]
    if windows.shape[1:] != (p.win[1], p.win[0]):
        raise ValueError(f"Las ventanas deben ser de {p.win[0]}×{p.win[1]}")
    votes = orientation_votes(windows, p.nbins)
    weights = block_weights(p)
    bw, bh = p.block
    nbx, nby = p.blocks
    out = []
    for bx in range(nbx):                     # por columnas, como OpenCV
        for by in range(nby):
            x0, y0 = bx * p.stride[0], by * p.stride[1]
            patch = votes[:, y0:y0 + bh, x0:x0 + bw, :]
            hist = np.einsum("nijb,ijxy->nxyb", patch, weights)          # celdas también por columnas
            out.append(l2hys(hist.reshape(len(windows), -1), p.l2hys))
    descriptors = np.concatenate(out, axis=1).astype(np.float32)
    return descriptors[0] if single else descriptors
