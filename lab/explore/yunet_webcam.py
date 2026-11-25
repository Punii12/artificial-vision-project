"""Prueba rápida de YuNet en el PC: webcam (o un vídeo) → detección → pixelado.

Usa el mismo modelo, el mismo OpenCV y los mismos parámetros que la app, así que sirve para ver
dónde falla YuNet y probar umbrales y resoluciones en segundos, sin tocar el móvil.

Uso (desde la raíz del repo):
    .venv/Scripts/python lab/explore/yunet_webcam.py              # webcam 0
    .venv/Scripts/python lab/explore/yunet_webcam.py video.mp4    # un vídeo

Teclas:  + / -  umbral    d  resolución de detección    b  cajas y puntos    q / Esc  salir

Solo se muestra la imagen YA pixelada (principio 3) y no se escribe nada a disco.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # para importar anon/ al ejecutarlo como script

from anon import config  # noqa: E402
from anon.boxes import detection_size, expand_box, pixel_rect, scale_box  # noqa: E402
from anon.pixelate import pixelate  # noqa: E402

THRESHOLD_STEP = 0.05
WINDOW = "Outis - YuNet (q para salir)"


def create_detector(threshold: float = config.YUNET_SCORE_THRESHOLD):
    return cv2.FaceDetectorYN.create(
        str(config.YUNET_MODEL), "", (config.DETECT_LONG_SIDE, config.DETECT_LONG_SIDE),
        threshold, config.YUNET_NMS_THRESHOLD, config.YUNET_TOP_K,
    )


def detect_faces(detector, frame_bgr: np.ndarray, long_side: int):
    """Como Pipeline.kt: reduce, detecta y devuelve [(caja en coords del fotograma, puntuación, puntos)]."""
    h, w = frame_bgr.shape[:2]
    dw, dh = detection_size(w, h, long_side)
    small = cv2.resize(frame_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
    detector.setInputSize((dw, dh))
    _, faces = detector.detect(small)
    if faces is None:
        return []
    sx, sy = w / dw, h / dh
    out = []
    for f in faces:
        box = scale_box(tuple(f[:4]), sx, sy)
        landmarks = f[4:14].reshape(5, 2) * (sx, sy)
        out.append((box, float(f[14]), landmarks))
    return out


def anonymize(frame: np.ndarray, detections) -> None:
    """Pixela en sitio todas las detecciones, con margen."""
    h, w = frame.shape[:2]
    for box, _, _ in detections:
        rect = pixel_rect(expand_box(box, config.ANON_MARGIN), w, h)
        if rect is not None:
            pixelate(frame, rect)


def draw_debug(frame, detections, lines, show_boxes):
    if show_boxes:
        for (x, y, bw, bh), score, landmarks in detections:
            cv2.rectangle(frame, (int(x), int(y)), (int(x + bw), int(y + bh)), (0, 255, 0), 1)
            cv2.putText(frame, f"{score:.2f}", (int(x), int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            for px, py in landmarks:
                cv2.circle(frame, (int(px), int(py)), 2, (0, 0, 255), -1)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main(source) -> None:
    is_webcam = isinstance(source, int)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"No se pudo abrir {source!r}")

    threshold = config.YUNET_SCORE_THRESHOLD
    long_side = config.DETECT_LONG_SIDE
    show_boxes = False
    detector = create_detector(threshold)
    frame_ms = 0.0
    last = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if is_webcam:
            frame = cv2.flip(frame, 1)                  # como un espejo, igual que la cámara frontal de la app

        t0 = time.perf_counter()
        detections = detect_faces(detector, frame, long_side)
        t1 = time.perf_counter()
        anonymize(frame, detections)
        t2 = time.perf_counter()

        now = time.perf_counter()
        frame_ms = 0.9 * frame_ms + 0.1 * (now - last) * 1000 if frame_ms else (now - last) * 1000
        last = now
        draw_debug(frame, detections, [
            f"{1000 / frame_ms:.1f} fps | det {1000 * (t1 - t0):.1f} ms | pix {1000 * (t2 - t1):.1f} ms",
            f"{len(detections)} caras | det {long_side} px | umbral {threshold:.2f}",
        ], show_boxes)
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in (ord("+"), ord("=")):
            threshold = min(0.95, threshold + THRESHOLD_STEP)
            detector.setScoreThreshold(threshold)
        elif key == ord("-"):
            threshold = max(0.05, threshold - THRESHOLD_STEP)
            detector.setScoreThreshold(threshold)
        elif key == ord("d"):
            options = config.DETECT_LONG_SIDE_OPTIONS
            long_side = options[(options.index(long_side) + 1) % len(options)]
        elif key == ord("b"):
            show_boxes = not show_boxes

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else 0)
