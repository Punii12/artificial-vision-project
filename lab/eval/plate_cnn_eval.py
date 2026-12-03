"""CNN de matrículas (models/plate_cnn.onnx) medida en el conjunto de TEST de UC3M-LP, como la usaría la app:
OpenCV DNN + decodificación de CenterNet (anon/centernet.py). Mismas métricas que lab/eval/plate_detect.py
(el HOG+SVM), para compararlos: detectadas (IoU ≥ 0,5), tapadas (≥ 90 % dentro de la máscara) y FP/imagen, por
ancho de la matrícula a 640 px.

El fotograma del móvil es la foto a 640 px; también se prueba a 480 px (más barato en el móvil). La red pide
lados múltiplos de 32: se rellena por abajo y por la derecha.

Uso, desde la raíz del repo:
    .venv/Scripts/python -I -X utf8 lab/eval/plate_cnn_eval.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # para importar anon/ y eval/

from anon import config  # noqa: E402
from anon.boxes import expand_box, inside_fraction, iou, scale_box  # noqa: E402
from anon.centernet import decode  # noqa: E402
from eval.plate_detect import ANON_MARGIN, COVER_FRACTION, WIDTH_BINS  # noqa: E402

PAD = 32


def network_input(rgb: np.ndarray) -> np.ndarray:
    """1 × 3 × H × W en float32, rellenado hasta múltiplos de 32 (relleno a 0 abajo y a la derecha)."""
    h, w = rgb.shape[:2]
    H, W = -(-h // PAD) * PAD, -(-w // PAD) * PAD
    canvas = np.zeros((H, W, 3), np.float32)
    canvas[:h, :w] = rgb
    return canvas.transpose(2, 0, 1)[None]


def detect(net, rgb: np.ndarray, threshold: float):
    net.setInput(network_input(rgb))
    heat, size, offset = net.forward(["heatmap", "size", "offset"])
    return decode(heat[0, 0], size[0], offset[0], config.PLATE_CNN_STRIDE, threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, default=config.PLATE_CNN_ONNX)
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument("--long-side", type=int, nargs="+", default=[640, 480])
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    net = cv2.dnn.readNetFromONNX(str(args.model))
    data = json.loads((config.UC3M_LP_DIR / "annotations.json").read_text(encoding="utf-8"))["images"]
    keys = sorted(k for k in data if k.startswith(args.split + "/"))
    if args.limit:
        keys = keys[:args.limit]
    names = " · ".join(f"{lo}–{hi if hi < 10_000 else '…'}" for lo, hi in WIDTH_BINS)

    for long_side in args.long_side:
        stats = {t: {"det": np.zeros(len(WIDTH_BINS)), "cov": np.zeros(len(WIDTH_BINS)), "fp": 0}
                 for t in args.thresholds}
        totals = np.zeros(len(WIDTH_BINS))
        elapsed = 0.0
        for key in keys:
            bgr = cv2.imread(str(config.UC3M_LP_DIR / f"{key}.jpg"), cv2.IMREAD_COLOR)
            s = long_side / max(bgr.shape[:2])
            rgb = cv2.cvtColor(cv2.resize(bgr, (round(bgr.shape[1] * s), round(bgr.shape[0] * s)),
                                          interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            found = detect(net, rgb, min(args.thresholds))
            elapsed += time.perf_counter() - t0
            plates = [scale_box(p["box"], s, s) for p in data[key]["plates"]]
            bins = [next(i for i, (lo, hi) in enumerate(WIDTH_BINS) if lo <= p["box"][2] / 2 < hi)
                    for p in data[key]["plates"]]
            for b in bins:
                totals[b] += 1
            for t in args.thresholds:
                kept = [box for box, score in found if score >= t]
                covers = [expand_box(k, ANON_MARGIN) for k in kept]
                for p, b in zip(plates, bins):
                    stats[t]["det"][b] += any(iou(k, p) >= 0.5 for k in kept)
                    stats[t]["cov"][b] += any(inside_fraction(p, c) >= COVER_FRACTION for c in covers)
                stats[t]["fp"] += sum(all(iou(k, p) < 0.3 for p in plates) for k in kept)

        n = len(keys)
        print(f"\n{args.split}, fotograma a {long_side} px: {n} imágenes, "
              f"{1000 * elapsed / n:.0f} ms/imagen (OpenCV DNN en el PC)")
        print(f"  matrículas por ancho a 640 px ({names}): {totals.astype(int).tolist()}")
        for t in args.thresholds:
            st = stats[t]
            det = " · ".join(f"{d / max(1, tot):.0%}" for d, tot in zip(st["det"], totals))
            cov = " · ".join(f"{c / max(1, tot):.0%}" for c, tot in zip(st["cov"], totals))
            print(f"  umbral {t:.2f}: detectadas {st['det'].sum() / totals.sum():.0%} ({det}) · "
                  f"tapadas {st['cov'].sum() / totals.sum():.0%} ({cov}) · {st['fp'] / n:.2f} FP/imagen")
        negatives_fp(net, args.split, long_side, args.thresholds, args.limit)


def negatives_fp(net, split: str, long_side: int, thresholds, limit: int = 0) -> None:
    """Falsos positivos en las fotos de COCO sin vehículos (lab/train/prepare_coco_negatives.py): todo lo que
    detecte ahí es un FP. Aparte, las que tienen texto probable (teclados, pantallas, libros…)."""
    path = config.COCO_NEG_DIR / "negatives.json"
    if not path.is_file():
        print(f"  (sin negativos en {config.COCO_NEG_DIR}: no se miden los FP fuera de la calle)")
        return
    data = json.loads(path.read_text(encoding="utf-8"))["images"]
    keys = sorted(k for k in data if k.startswith(split + "/"))
    if limit:
        keys = keys[:limit]
    counts = {t: np.zeros(2) for t in thresholds}                 # [todas, con texto]
    with_fp = {t: 0 for t in thresholds}
    n_text = sum(data[k]["text"] for k in keys)
    for key in keys:
        bgr = cv2.imread(str(config.COCO_NEG_DIR / f"{key}.jpg"), cv2.IMREAD_COLOR)
        s = long_side / max(bgr.shape[:2])
        rgb = cv2.cvtColor(cv2.resize(bgr, (round(bgr.shape[1] * s), round(bgr.shape[0] * s)),
                                      interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        scores = [score for _, score in detect(net, rgb, min(thresholds))]
        for t in thresholds:
            k = sum(score >= t for score in scores)
            counts[t] += [k, k if data[key]["text"] else 0]
            with_fp[t] += k > 0
    print(f"  negativos de COCO ({split}, sin vehículos): {len(keys)} fotos, {n_text} con texto probable")
    for t in thresholds:
        print(f"  umbral {t:.2f}: {counts[t][0] / len(keys):.2f} FP/imagen ({with_fp[t] / len(keys):.0%} de las fotos "
              f"con alguno) · con texto: {counts[t][1] / max(1, n_text):.2f} FP/imagen")


if __name__ == "__main__":
    main()
