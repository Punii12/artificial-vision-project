"""Correlación cruzada normalizada (NCC, temas 5 y 6) a mano con NumPy: dónde aparece una plantilla en una imagen.

Equivale a cv2.matchTemplate(imagen, plantilla, cv2.TM_CCOEFF_NORMED), y test_ncc.py lo comprueba
(diferencia < 1e-4). En la app, el tracker v2 la usa (con OpenCV) para volver a encontrar una cara que
YuNet ha perdido: track/NccRelocalizer.kt.

Para cada posición (x, y) de la plantilla T (h × w, n = h·w píxeles) sobre la imagen I:

            Σ (T − T̄) · (I_xy − Ī_xy)
    R(x,y) = ─────────────────────────────────────────
             √( Σ (T − T̄)² · Σ (I_xy − Ī_xy)² )

donde I_xy es el trozo de imagen bajo la plantilla e Ī_xy su media. R ∈ [−1, 1], y no cambia si la imagen se
aclara u oscurece (I → a·I + b, con a > 0): por eso sirve para seguir una cara aunque cambie la luz.

- Numerador: como la plantilla centrada T − T̄ suma 0, Σ (T − T̄)·Ī_xy = 0, y basta con Σ (T − T̄)·I_xy:
  una correlación de la imagen con la plantilla centrada.
- Denominador: Σ (I_xy − Ī_xy)² = Σ I_xy² − (Σ I_xy)² / n, que sale de las imágenes integrales de I y de I²
  (las mismas del Viola-Jones, haar.integral_images) con 4 accesos por posición.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from anon.haar import integral_images, rect_sum

# Como OpenCV: si |numerador| supera un poco al denominador (por redondeo), se satura a ±1; si lo supera
# mucho (ventana o plantilla lisas, denominador 0), la NCC no está definida y se devuelve 0.
SATURATE_MARGIN = 1.125


def ncc_map(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """NCC de `template` en cada posición de `image` (ambas en gris). Devuelve una matriz
    (H − h + 1) × (W − w + 1) en float32, como cv2.matchTemplate con TM_CCOEFF_NORMED."""
    img = image.astype(np.float64)
    tpl = template.astype(np.float64)
    h, w = tpl.shape
    n = h * w

    # Plantilla lisa: la NCC no está definida. OpenCV devuelve 1 en todas partes (un caso especial de
    # templmatch.cpp) y aquí se copia. Ojo: una plantilla lisa "encaja" en cualquier sitio, así que quien
    # use la NCC para seguir algo no debe aceptarla nunca (la app las descarta al guardarlas).
    centered = tpl - tpl.mean()
    if (centered ** 2).sum() < np.finfo(np.float64).eps:
        return np.ones((img.shape[0] - h + 1, img.shape[1] - w + 1), np.float32)

    # Numerador: correlación con la plantilla centrada, ventana a ventana.
    windows = sliding_window_view(img, (h, w))                   # vista: no copia la imagen
    num = np.einsum("ijkl,kl->ij", windows, centered)

    # Denominador: energía de la plantilla centrada × energía de cada ventana centrada (con integrales).
    ii, sq = integral_images(image)
    ys, xs = np.mgrid[0:img.shape[0] - h + 1, 0:img.shape[1] - w + 1]
    s = rect_sum(ii, xs, ys, w, h).astype(np.float64)
    s2 = rect_sum(sq, xs, ys, w, h).astype(np.float64)
    window_energy = np.maximum(s2 - s * s / n, 0)
    den = np.sqrt(window_energy * (centered ** 2).sum())

    out = np.zeros_like(num)
    ok = np.abs(num) < den
    out[ok] = num[ok] / den[ok]
    near = ~ok & (np.abs(num) < den * SATURATE_MARGIN)
    out[near] = np.sign(num[near])
    return out.astype(np.float32)


def best_match(image: np.ndarray, template: np.ndarray):
    """Posición (x, y) de la esquina de la plantilla donde la NCC es máxima, y ese valor.
    Como cv2.minMaxLoc sobre ncc_map: con empate, la primera en orden de lectura."""
    r = ncc_map(image, template)
    y, x = np.unravel_index(np.argmax(r), r.shape)
    return int(x), int(y), float(r[y, x])
