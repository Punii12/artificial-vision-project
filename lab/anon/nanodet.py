"""Vehículos con NanoDet-Plus (opencv_zoo, licencia Apache 2.0): preproceso y decodificación en NumPy.

Para qué: las matrículas solo se buscan dentro de los vehículos (rama matriculas-coches). Así, el texto, los
teclados o las pantallas ya no se confunden con matrículas.
- Primero fue en la app, antes de la CNN de matrículas. Tardaba unos 450–500 ms por búsqueda en el móvil.
- Ahora es el "profesor": etiqueta los vehículos de UC3M-LP (lab/train/label_uc3m_vehicles.py) para entrenar la
  cabeza de vehículos de la propia CNN, que en el móvil hace lo mismo en una sola pasada.
- En lab/eval/plate_cars_eval.py se sigue comparando con él.

El modelo es `object_detection_nanodet_2022nov.onnx` de opencv_zoo (NanoDet-Plus-m-1.5x, entrenado con COCO),
en lab/models/nanodet.onnx (en git, con su licencia).

- Entrada: 1 × 3 × 416 × 416, BGR normalizado con la media y la desviación de NanoDet. El tamaño está fijo
  dentro del ONNX, así que un fotograma de 640×480 se reduce a 416×312 y se centra con bandas negras
  (*letterbox*).
- Salida: por cada nivel (pasos 8, 16 y 32), una fila por punto de la rejilla, en orden de filas, con:
	- las puntuaciones de las 80 clases de COCO, ya con sigmoide;
	- las distancias del punto a los lados izquierdo, superior, derecho e inferior, cada una como una
	  distribución sobre 0…7 (Generalized Focal Loss). La distancia es su esperanza, por el paso.
- El punto de cada celda está en (columna · paso + (paso − 1) / 2, fila · paso + (paso − 1) / 2), como en el
  código de referencia de opencv_zoo.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from anon import config
from anon.boxes import round_half_up
from anon.nms import nms

STRIDES = (8, 16, 32)
REG_MAX = 7                                           # distancias en 0…7 pasos
MEAN = np.array([103.53, 116.28, 123.675], np.float32)   # BGR
STD = np.array([57.375, 57.12, 58.395], np.float32)
VEHICLE_CLASSES = (2, 3, 5, 7)                        # coche, moto, autobús, camión (índices de COCO)


@dataclass(frozen=True)
class Letterbox:
    scale: float      # imagen → entrada de la red
    left: int         # banda a la izquierda (px de la entrada)
    top: int          # banda arriba


def letterbox_params(w: int, h: int, side: int = config.NANODET_SIDE) -> tuple:
    """(Letterbox, ancho y alto de la imagen reducida) para meter w×h en side×side sin deformarla."""
    scale = side / max(w, h)
    nw, nh = round_half_up(w * scale), round_half_up(h * scale)
    return Letterbox(scale, (side - nw) // 2, (side - nh) // 2), nw, nh


def network_input(bgr: np.ndarray, side: int = config.NANODET_SIDE) -> tuple:
    """Blob 1 × 3 × side × side (float32, normalizado) y el Letterbox para deshacerlo."""
    lb, nw, nh = letterbox_params(bgr.shape[1], bgr.shape[0], side)
    canvas = np.zeros((side, side, 3), np.float32)
    canvas[lb.top:lb.top + nh, lb.left:lb.left + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = (canvas - MEAN) / STD                    # las bandas quedan en (0 − media) / desviación, como en zoo
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None]), lb


def anchor_points(side: int, stride: int) -> np.ndarray:
    """Puntos (x, y) de la rejilla de un nivel, en orden de filas: N × 2."""
    n = side // stride
    c = np.arange(n) * stride + 0.5 * (stride - 1)
    xs, ys = np.meshgrid(c, c)
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


def decode(levels, side: int, classes, threshold: float) -> list:
    """[(caja (x, y, w, h) en px de la entrada, puntuación, clase)] con puntuación ≥ threshold, sin NMS.

    `levels`: por nivel, (puntuaciones N × 80, distancias N × 4·(REG_MAX+1)). La puntuación de un punto es la
    mayor entre `classes`, y su clase, la de esa puntuación."""
    classes = np.asarray(classes)
    out = []
    for stride, (cls, reg) in zip(STRIDES, levels):
        cls = np.asarray(cls).reshape(-1, cls.shape[-1])
        reg = np.asarray(reg).reshape(-1, 4, REG_MAX + 1)
        sub = cls[:, classes]
        best = sub.argmax(axis=1)
        score = sub[np.arange(len(sub)), best]
        keep = np.nonzero(score >= threshold)[0]
        if len(keep) == 0:
            continue
        logits = reg[keep]
        p = np.exp(logits - logits.max(axis=2, keepdims=True))
        dist = (p / p.sum(axis=2, keepdims=True)) @ np.arange(REG_MAX + 1, dtype=np.float32) * stride
        pts = anchor_points(side, stride)[keep]
        for (px, py), (l, t, r, b), s, c in zip(pts, dist, score[keep], classes[best[keep]]):
            out.append(((float(px - l), float(py - t), float(l + r), float(t + b)), float(s), int(c)))
    return out


def split_outputs(outs, side: int = config.NANODET_SIDE) -> list:
    """Las 6 salidas de la red, por nivel (paso 8, 16, 32): [(puntuaciones, distancias)]. Se reconocen por su
    forma (N filas, 80 o 4·8 columnas), no por su orden, que depende de OpenCV."""
    by_shape = {(int(np.prod(o.shape[:-1])), o.shape[-1]): o for o in outs}
    levels = []
    for stride in STRIDES:
        n = (side // stride) ** 2
        cls, reg = by_shape.get((n, 80)), by_shape.get((n, 4 * (REG_MAX + 1)))
        if cls is None or reg is None:
            raise ValueError(f"Salidas de NanoDet inesperadas: {[o.shape for o in outs]}")
        levels.append((cls.reshape(n, 80), reg.reshape(n, 4 * (REG_MAX + 1))))
    return levels


def unletterbox(box, lb: Letterbox, image_w: int, image_h: int):
    """Caja de la entrada de la red → px de la imagen original, recortada a la imagen."""
    x0 = min(max((box[0] - lb.left) / lb.scale, 0.0), image_w)
    y0 = min(max((box[1] - lb.top) / lb.scale, 0.0), image_h)
    x1 = min(max((box[0] + box[2] - lb.left) / lb.scale, 0.0), image_w)
    y1 = min(max((box[1] + box[3] - lb.top) / lb.scale, 0.0), image_h)
    return (x0, y0, x1 - x0, y1 - y0)


def detect_vehicles(net, bgr: np.ndarray, threshold: float = config.CAR_SCORE_THRESHOLD,
                    nms_iou: float = config.CAR_NMS_IOU) -> list:
    """[(caja en px de `bgr`, puntuación)] de los vehículos, de mayor a menor puntuación (NMS sin clases)."""
    blob, lb = network_input(bgr)
    net.setInput(blob)
    outs = net.forward(net.getUnconnectedOutLayersNames())
    found = decode(split_outputs(outs), config.NANODET_SIDE, VEHICLE_CLASSES, threshold)
    boxes = [unletterbox(b, lb, bgr.shape[1], bgr.shape[0]) for b, _, _ in found]
    scores = [s for _, s, _ in found]
    return [(boxes[i], scores[i]) for i in nms(boxes, scores, nms_iou)]
