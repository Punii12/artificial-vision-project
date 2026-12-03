"""Detector de matrículas HOG+SVM por ventana deslizante, medido en el conjunto de TEST de UC3M-LP (H5).

Usa el modelo de lab/train/train_plate_svm.py con cv2.HOGDescriptor (setSVMDetector + detectMultiScale), lo
mismo que haría la app, y NMS (anon/nms.py). Por cada modo de imagen y umbral:
  detectada   alguna detección con IoU ≥ 0,5 con la matrícula
  tapada      la matrícula queda dentro (≥ 90 % de su área) de alguna detección ampliada ANON_MARGIN, como la
              taparía la app: lo que importa para el producto
  FP/imagen   detecciones que no se solapan con ninguna matrícula (IoU < 0,3)
Por anchos de matrícula a 640 px (lo que ve el móvil): una de < 40 px no se puede leer, y taparla importa poco.

Modos de imagen:
  640      la foto reducida a 640 px (el fotograma del móvil). La ventana mide 112 px: solo caben matrículas
           de ≥ 112 px.
  640x2    la misma imagen de 640 px ampliada ×2: caben matrículas de ≥ 56 px a 640 (sin más información).
  1280     la foto a 1280 px (más resolución de la que tiene el móvil), como referencia.

Uso, desde la raíz del repo:
    .venv/Scripts/python -I -X utf8 lab/eval/plate_detect.py
    .venv/Scripts/python -I -X utf8 lab/eval/plate_detect.py --modes 640x2 --thresholds -0.5 0 0.5 --limit 100
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # para importar anon/ al ejecutarlo como script

from anon import config  # noqa: E402
from anon.boxes import expand_box, iou, scale_box  # noqa: E402
from anon.nms import nms  # noqa: E402

WIDTH_BINS = [(0, 40), (40, 60), (60, 100), (100, 10_000)]     # ancho de la matrícula a 640 px
NMS_IOU = 0.3
COVER_FRACTION = 0.9
ANON_MARGIN = 0.15                                              # el de la app (Config.ANON_MARGIN)


def inside_fraction(inner, outer) -> float:
    ix = min(inner[0] + inner[2], outer[0] + outer[2]) - max(inner[0], outer[0])
    iy = min(inner[1] + inner[3], outer[1] + outer[3]) - max(inner[1], outer[1])
    return max(0.0, ix) * max(0.0, iy) / (inner[2] * inner[3]) if ix > 0 and iy > 0 else 0.0


def load_detector(path: Path) -> cv2.HOGDescriptor:
    m = json.loads(path.read_text(encoding="utf-8"))
    d = cv2.HOGDescriptor(tuple(m["win"]), tuple(m["block"]), tuple(m["stride"]), tuple(m["cell"]), m["nbins"])
    d.setSVMDetector(np.array(m["detector"], np.float32))
    return d


def image_for(gray1280: np.ndarray, mode: str):
    """La imagen en la que se detecta y la escala de la foto de 1280 px a ella."""
    h, w = gray1280.shape
    if mode == "1280":
        return gray1280, 1.0
    s = 640 / max(w, h)
    small = cv2.resize(gray1280, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    if mode == "640":
        return small, s
    if mode == "640x2":
        return cv2.resize(small, (small.shape[1] * 2, small.shape[0] * 2), interpolation=cv2.INTER_LINEAR), 2 * s
    raise ValueError(mode)


def evaluate(detector, images: dict, mode: str, thresholds, limit: int = 0):
    keys = sorted(images)[:limit] if limit else sorted(images)
    stats = {t: {"det": np.zeros(len(WIDTH_BINS)), "cov": np.zeros(len(WIDTH_BINS)), "fp": 0} for t in thresholds}
    totals = np.zeros(len(WIDTH_BINS))
    elapsed = 0.0
    for key in keys:
        gray = cv2.imread(str(config.UC3M_LP_DIR / f"{key}.jpg"), cv2.IMREAD_GRAYSCALE)
        img, s = image_for(gray, mode)
        t0 = time.perf_counter()
        found, scores = detector.detectMultiScale(img, hitThreshold=min(thresholds),
                                                  winStride=(config.PLATE_HOG_STRIDE,) * 2,
                                                  scale=config.PLATE_HOG_SCALE, groupThreshold=0)
        elapsed += time.perf_counter() - t0
        boxes = [tuple(float(v) for v in r) for r in found]
        scores = list(np.ravel(scores)) if len(boxes) else []
        plates = [scale_box(p["box"], s, s) for p in images[key]["plates"]]
        widths640 = [p["box"][2] * 640 / 1280 for p in images[key]["plates"]]
        bins = [next(i for i, (lo, hi) in enumerate(WIDTH_BINS) if lo <= w < hi) for w in widths640]
        for b in bins:
            totals[b] += 1
        for t in thresholds:
            idx = [i for i, sc in enumerate(scores) if sc >= t]
            kept = [boxes[idx[k]] for k in nms([boxes[i] for i in idx], [scores[i] for i in idx], NMS_IOU)]
            covers = [expand_box(b, ANON_MARGIN) for b in kept]
            for p, b in zip(plates, bins):
                stats[t]["det"][b] += any(iou(k, p) >= 0.5 for k in kept)
                stats[t]["cov"][b] += any(inside_fraction(p, c) >= COVER_FRACTION for c in covers)
            stats[t]["fp"] += sum(all(iou(k, p) < 0.3 for p in plates) for k in kept)
    return stats, totals, len(keys), 1000 * elapsed / max(1, len(keys))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, default=config.PLATE_MODEL)
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument("--modes", nargs="+", default=["640", "640x2", "1280"])
    parser.add_argument("--thresholds", type=float, nargs="+", default=[-0.5, 0.0, 0.5, 1.0])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    detector = load_detector(args.model)
    data = json.loads((config.UC3M_LP_DIR / "annotations.json").read_text(encoding="utf-8"))["images"]
    images = {k: v for k, v in data.items() if k.startswith(args.split + "/")}
    names = " · ".join(f"{lo}–{hi if hi < 10_000 else '…'}" for lo, hi in WIDTH_BINS)
    for mode in args.modes:
        stats, totals, n, ms = evaluate(detector, images, mode, args.thresholds, args.limit)
        print(f"\n{args.split}, modo {mode}: {n} imágenes, {ms:.0f} ms/imagen (detectMultiScale en el PC)")
        print(f"  matrículas por ancho a 640 px ({names}): {totals.astype(int).tolist()}")
        for t in args.thresholds:
            st = stats[t]
            det = " · ".join(f"{d / max(1, tot):.0%}" for d, tot in zip(st["det"], totals))
            cov = " · ".join(f"{c / max(1, tot):.0%}" for c, tot in zip(st["cov"], totals))
            print(f"  umbral {t:+.1f}: detectadas {st['det'].sum() / totals.sum():.0%} ({det}) · "
                  f"tapadas {st['cov'].sum() / totals.sum():.0%} ({cov}) · {st['fp'] / n:.1f} FP/imagen")


if __name__ == "__main__":
    main()
