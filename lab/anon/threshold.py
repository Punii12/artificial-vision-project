"""Umbralización (tema 3) a mano con NumPy: el método de Otsu.

Otsu elige el umbral que mejor separa el histograma en dos clases: el que maximiza la varianza entre
clases, q1·q2·(μ1 − μ2)², donde q1, q2 son la proporción de píxeles de cada clase y μ1, μ2 sus medias.

Equivale a cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU), y test_plates.py lo comprueba.
El bucle es el mismo que el de OpenCV (incluidos los casos que se saltan), para que el umbral sea idéntico.
"""

import numpy as np

EPS = np.finfo(np.float32).eps   # OpenCV usa FLT_EPSILON para saltarse umbrales con una clase vacía


def otsu_threshold(gray: np.ndarray) -> int:
    """Umbral de Otsu para una imagen de 8 bits."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    scale = 1.0 / gray.size
    mu = float((np.arange(256) * hist).sum()) * scale   # media de toda la imagen
    mu1 = q1 = 0.0
    best_sigma = best_t = 0.0
    for t in range(256):
        p = hist[t] * scale
        mu1 *= q1                      # deshace la media de la clase 1 para añadirle el nivel t
        q1 += p
        q2 = 1.0 - q1
        if min(q1, q2) < EPS or max(q1, q2) > 1.0 - EPS:
            continue
        mu1 = (mu1 + t * p) / q1
        mu2 = (mu - q1 * mu1) / q2
        sigma = q1 * q2 * (mu1 - mu2) ** 2
        if sigma > best_sigma:
            best_sigma, best_t = sigma, t
    return int(best_t)


def binarize(gray: np.ndarray, t: int) -> np.ndarray:
    """255 donde el píxel supera el umbral (estrictamente), 0 en el resto. Como THRESH_BINARY."""
    return np.where(gray > t, 255, 0).astype(np.uint8)
