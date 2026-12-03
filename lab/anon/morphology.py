"""Morfología (tema 4) a mano con NumPy, con elemento estructurante rectangular.

- Dilatación: cada píxel toma el máximo de su vecindad kw × kh (agranda lo blanco, rellena huecos).
- Erosión: el mínimo (encoge lo blanco).
- Cierre = dilatación y después erosión: une manchas blancas cercanas sin agrandarlas. Con un rectángulo
  ancho y bajo, junta los caracteres de una matrícula en una sola mancha horizontal.
- Apertura = erosión y después dilatación: rompe los puentes finos que unen manchas (la matrícula con la
  rejilla o el parachoques) sin encoger las manchas gruesas.

Con un rectángulo, el máximo (o mínimo) en kw × kh es separable: primero en horizontal y luego en vertical.
Fuera de la imagen no cuenta: se rellena con 0 al dilatar y con 255 al erosionar, como hace OpenCV por
defecto. Equivale a cv2.dilate, cv2.erode y cv2.morphologyEx(MORPH_CLOSE) con
cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)), y test_plates.py lo comprueba.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _rect_filter(img: np.ndarray, kw: int, kh: int, pad_value: int, reduce) -> np.ndarray:
    if kw % 2 == 0 or kh % 2 == 0:
        raise ValueError("El elemento estructurante debe tener lados impares (ancla en el centro)")
    padded = np.pad(img, ((kh // 2, kh // 2), (kw // 2, kw // 2)), constant_values=pad_value)
    rows = reduce(sliding_window_view(padded, kw, axis=1), axis=-1)      # en horizontal
    return reduce(sliding_window_view(rows, kh, axis=0), axis=-1)        # y en vertical


def dilate_rect(img: np.ndarray, kw: int, kh: int) -> np.ndarray:
    return _rect_filter(img, kw, kh, 0, np.max)


def erode_rect(img: np.ndarray, kw: int, kh: int) -> np.ndarray:
    return _rect_filter(img, kw, kh, 255, np.min)


def close_rect(img: np.ndarray, kw: int, kh: int) -> np.ndarray:
    return erode_rect(dilate_rect(img, kw, kh), kw, kh)


def open_rect(img: np.ndarray, kw: int, kh: int) -> np.ndarray:
    """Apertura = erosión y después dilatación: quita lo blanco más estrecho que el rectángulo (puentes finos
    entre manchas) sin encoger lo demás. Como cv2.morphologyEx(MORPH_OPEN)."""
    return dilate_rect(erode_rect(img, kw, kh), kw, kh)
