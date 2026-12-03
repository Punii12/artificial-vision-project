"""Filtros lineales (tema 2) a mano con NumPy. De momento, Sobel en x para las matrículas (anon/plates.py).

Equivalen a cv2.Sobel y cv2.convertScaleAbs, y test_plates.py lo comprueba (iguales, no parecidos).
"""

import numpy as np

# Derivada en x (columna de la derecha menos la de la izquierda) suavizada en y con [1, 2, 1].
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])


def correlate3x3(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Correlación con un núcleo 3×3 (como cv2.filter2D), en enteros. El borde se rellena reflejando sin
    repetir el píxel del borde (…cb|abc…), que es el BORDER_REFLECT_101 por defecto de OpenCV."""
    padded = np.pad(gray.astype(np.int32), 1, mode="reflect")
    h, w = gray.shape
    out = np.zeros((h, w), np.int32)
    for dy in range(3):
        for dx in range(3):
            if kernel[dy, dx]:
                out += kernel[dy, dx] * padded[dy:dy + h, dx:dx + w]
    return out


def sobel_x(gray: np.ndarray) -> np.ndarray:
    """Derivada horizontal: alta donde hay bordes verticales. Como cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)."""
    return correlate3x3(gray, SOBEL_X)


def abs_to_uint8(values: np.ndarray) -> np.ndarray:
    """|valor|, saturado a 255. Como cv2.convertScaleAbs con los valores por defecto."""
    return np.minimum(np.abs(values), 255).astype(np.uint8)
