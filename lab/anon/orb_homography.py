"""Movimiento de la cámara entre dos fotogramas: ORB + ratio test + homografía con RANSAC (tema 6).

En la app es track/CameraMotion.kt (tracker v3): con la homografía H_t, la posición de cada cara perdida se
corrige por lo que se ha movido la cámara, antes de predecir con su velocidad.

ORB y RANSAC son de OpenCV (CLAUDE.md §9: no son objeto del proyecto). Aquí va lo demás:
- La máscara: solo se usan puntos FUERA de las cajas de las caras (ampliadas), porque las personas se mueven
  por su cuenta y falsearían el movimiento de la cámara.
- El ratio test de Lowe: un emparejamiento vale si su distancia es claramente menor que la del segundo mejor.
- La vuelta a la identidad: con pocos inliers, o con una homografía absurda, mejor suponer que la cámara no se
  ha movido que mover las máscaras a un sitio equivocado.
- Aplicar H a puntos, en coordenadas homogéneas.
"""

import cv2
import numpy as np

from anon.boxes import expand_box, pixel_rect

IDENTITY = np.eye(3)


def apply_homography(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Aplica H a puntos (N × 2): [x', y', w'] = H · [x, y, 1], y se divide entre w'. Como cv2.perspectiveTransform."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    homog = np.hstack([p, np.ones((len(p), 1))]) @ np.asarray(H, np.float64).T
    return homog[:, :2] / homog[:, 2:3]


def box_mask(shape, boxes, margin: float) -> np.ndarray:
    """Máscara para ORB: 255 en toda la imagen menos en las cajas ampliadas `margin` (0 = no buscar puntos ahí)."""
    mask = np.full(shape[:2], 255, np.uint8)
    for box in boxes:
        r = pixel_rect(expand_box(box, margin), shape[1], shape[0])
        if r is not None:
            left, top, right, bottom = r
            mask[top:bottom, left:right] = 0
    return mask


def ratio_test(distances: np.ndarray, ratio: float) -> np.ndarray:
    """Ratio test de Lowe. `distances`: N × 2, la distancia al mejor y al segundo mejor candidato de cada punto.
    Devuelve qué emparejamientos valen: los que están claramente más cerca del mejor que del segundo."""
    d = np.asarray(distances, np.float64)
    return d[:, 0] < ratio * d[:, 1]


def is_plausible(H: np.ndarray, max_scale_change: float, max_perspective: float) -> bool:
    """¿Puede ser el movimiento de una cámara entre dos fotogramas seguidos? Se descartan las H que dan la
    vuelta a la imagen o la escalan mucho (det de la parte lineal lejos de 1) y las de mucha perspectiva."""
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
        return False
    H = H / H[2, 2]
    det = np.linalg.det(H[:2, :2])
    return (abs(det - 1) <= max_scale_change
            and abs(H[2, 0]) <= max_perspective and abs(H[2, 1]) <= max_perspective)


def estimate_motion(prev_gray, gray, prev_boxes, boxes, *, n_features: int, ratio: float, ransac_px: float,
                    min_inliers: int, mask_margin: float, max_scale_change: float, max_perspective: float):
    """Homografía H que lleva puntos del fotograma anterior al actual, y su número de inliers.

    Con pocos inliers (< min_inliers) o una H poco plausible, devuelve la identidad: la cámara "no se ha movido".
    """
    orb = cv2.ORB_create(nfeatures=n_features)
    kp1, des1 = orb.detectAndCompute(prev_gray, box_mask(prev_gray.shape, prev_boxes, mask_margin))
    kp2, des2 = orb.detectAndCompute(gray, box_mask(gray.shape, boxes, mask_margin))
    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return IDENTITY.copy(), 0

    pairs = [m for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des1, des2, k=2) if len(m) == 2]
    if not pairs:
        return IDENTITY.copy(), 0
    keep = ratio_test([[best.distance, second.distance] for best, second in pairs], ratio)
    good = [best for (best, _), ok in zip(pairs, keep) if ok]
    if len(good) < min_inliers:
        return IDENTITY.copy(), 0

    src = np.float32([kp1[m.queryIdx].pt for m in good])
    dst = np.float32([kp2[m.trainIdx].pt for m in good])
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    n = 0 if inliers is None else int(inliers.sum())
    if n < min_inliers or not is_plausible(H, max_scale_change, max_perspective):
        return IDENTITY.copy(), n
    return H / H[2, 2], n
