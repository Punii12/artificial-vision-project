"""Candidatas a matrícula (CLAUDE.md §5.3, temas 2–4), con las piezas hechas a mano:

1. Sobel en x (filters.py): los caracteres de una matrícula tienen muchos bordes verticales.
2. Umbral de Otsu (threshold.py): se quedan los bordes fuertes.
3. Cierre con un rectángulo ancho y bajo (morphology.py): los bordes de los caracteres se juntan en una
   mancha horizontal.
4. Apertura (morphology.py): rompe los puentes finos que unen la matrícula con otros bordes (rejilla,
   faros, parachoques). Medido con UC3M-LP: sin ella, más de la mitad de las matrículas se fundían.
5. Componentes conexas (components.py), filtradas por la proporción de su caja y por su área. La proporción
   va de 2 a 8, no de 3 a 6: la mancha cubre los caracteres (más alargada que la matrícula, ~6,5:1) y, con
   la matrícula girada o en perspectiva, la caja sale más alta (medido: ~2,4:1 en las que se perdían).

Las candidatas no son detecciones: después hay que verificarlas (HOG+SVM). Lo que importa aquí es el recall:
si una matrícula no sale como candidata, el SVM no puede arreglarlo (CLAUDE.md §5.3).
"""

from dataclasses import dataclass

import numpy as np

from anon import config
from anon.components import connected_components
from anon.filters import abs_to_uint8, sobel_x
from anon.morphology import close_rect, open_rect
from anon.threshold import binarize, otsu_threshold


@dataclass
class CandidateSteps:
    """Las imágenes intermedias, para enseñarlas o depurar."""
    edges: np.ndarray      # |Sobel x|, en 8 bits
    threshold: int         # umbral de Otsu sobre `edges`
    binary: np.ndarray     # bordes fuertes
    closed: np.ndarray     # tras el cierre
    opened: np.ndarray     # tras la apertura
    boxes: list            # candidatas: (x, y, w, h)


def plate_candidates(gray: np.ndarray,
                     close_w: int = config.PLATE_CLOSE_W, close_h: int = config.PLATE_CLOSE_H,
                     open_w: int = config.PLATE_OPEN_W, open_h: int = config.PLATE_OPEN_H,
                     aspect_min: float = config.PLATE_ASPECT_MIN, aspect_max: float = config.PLATE_ASPECT_MAX,
                     min_area_frac: float = config.PLATE_MIN_AREA_FRAC,
                     max_area_frac: float = config.PLATE_MAX_AREA_FRAC) -> CandidateSteps:
    """Cajas (x, y, w, h) candidatas a matrícula en una imagen en gris, y los pasos intermedios."""
    edges = abs_to_uint8(sobel_x(gray))
    t = otsu_threshold(edges)
    binary = binarize(edges, t)
    closed = close_rect(binary, close_w, close_h)
    opened = open_rect(closed, open_w, open_h)

    image_area = gray.shape[0] * gray.shape[1]
    boxes = []
    for x, y, w, h, _ in connected_components(opened):
        area = w * h
        if (aspect_min <= w / h <= aspect_max
                and min_area_frac * image_area <= area <= max_area_frac * image_area):
            boxes.append((x, y, w, h))
    return CandidateSteps(edges, t, binary, closed, opened, boxes)
