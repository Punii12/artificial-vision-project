"""Matrículas buscadas dentro de los vehículos (NanoDet + CNN de matrículas, anon/plate_search.py) frente a la
CNN sola en toda la imagen (v2), en UC3M-LP test y en las fotos de COCO sin vehículos.

Mismas métricas que lab/eval/plate_cnn_eval.py: tapadas (≥ 90 % dentro de alguna máscara, con el margen de la
app; las zonas probables también tapan) y FP/imagen. Además, cuántas zonas probables salen y cuánto tapan, y
el tiempo de cada parte en el PC (en el móvil irá en un hilo aparte).

Uso, desde la raíz del repo:
    .venv/Scripts/python -I -X utf8 lab/eval/plate_cars_eval.py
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
from anon.boxes import detection_size, expand_box, inside_fraction, iou, scale_box  # noqa: E402
from anon.nanodet import detect_vehicles  # noqa: E402
from anon.plate_search import car_crop, combine, crop_scale, crop_size, from_crop  # noqa: E402
from eval.plate_cnn_eval import detect as plate_detect  # noqa: E402
from eval.plate_detect import ANON_MARGIN, COVER_FRACTION, WIDTH_BINS  # noqa: E402

FRAME_LONG_SIDE = 640          # el fotograma de la app


def find_plates(car_net, plate_net, bgr: np.ndarray, plate_threshold: float, times: dict):
    """Lo que hará la app en su hilo de matrículas: (vehículos, matrículas, zonas), en px de `bgr`."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t0 = time.perf_counter()
    cars = detect_vehicles(car_net, bgr)
    t1 = time.perf_counter()
    crop_plates = []
    for car, _ in cars:
        rect = car_crop(car, w, h)
        size = crop_size(rect, crop_scale(rect[2] - rect[0], rect[3] - rect[1])) if rect else None
        if size is None:
            continue
        crop = rgb[rect[1]:rect[3], rect[0]:rect[2]]
        up = size[0] > crop.shape[1]
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR if up else cv2.INTER_AREA)
        crop_plates += [(from_crop(b, rect, size), s) for b, s in plate_detect(plate_net, crop.astype(np.float32),
                                                                                 plate_threshold)]
    t2 = time.perf_counter()
    sw, sh = detection_size(w, h, config.PLATE_FULL_LONG_SIDE)
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    full = [(scale_box(b, w / sw, h / sh), s) for b, s in plate_detect(plate_net, small, config.PLATE_FULL_THRESHOLD)]
    t3 = time.perf_counter()
    plates, zones = combine(cars, crop_plates, full)
    for name, dt in (("NanoDet", t1 - t0), ("recortes", t2 - t1), ("imagen entera reducida", t3 - t2)):
        times[name] = times.get(name, 0.0) + dt
    return cars, plates, zones


def load(root: Path, json_name: str, split: str, key: str):
    data = json.loads((root / json_name).read_text(encoding="utf-8"))["images"]
    return [(k, [p["box"] for p in v.get(key, [])]) for k, v in sorted(data.items()) if k.startswith(split + "/")]


def frame(root: Path, key: str):
    bgr = cv2.imread(str(root / f"{key}.jpg"), cv2.IMREAD_COLOR)
    s = FRAME_LONG_SIDE / max(bgr.shape[:2])
    return cv2.resize(bgr, (round(bgr.shape[1] * s), round(bgr.shape[0] * s)), interpolation=cv2.INTER_AREA), s


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plate-thresholds", type=float, nargs="+", default=[config.PLATE_CNN_THRESHOLD, 0.2])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    car_net = cv2.dnn.readNetFromONNX(str(config.NANODET_MODEL))
    plate_net = cv2.dnn.readNetFromONNX(str(config.PLATE_CNN_ONNX))
    sets = [("UC3M-LP test", config.UC3M_LP_DIR, load(config.UC3M_LP_DIR, "annotations.json", "test", "plates")),
            ("COCO sin vehículos (test)", config.COCO_NEG_DIR,
             load(config.COCO_NEG_DIR, "negatives.json", "test", "plates"))]
    names = " · ".join(f"{lo}–{hi if hi < 10_000 else '…'}" for lo, hi in WIDTH_BINS)
    for title, root, items in sets:
        items = items[:args.limit] if args.limit else items
        variants = {"v2: toda la imagen a 640": None} | {f"en vehículos, matrícula ≥ {t}": t
                                                          for t in args.plate_thresholds}
        stats = {v: {"cov": np.zeros(len(WIDTH_BINS)), "fp": 0, "zones": 0, "zone_area": 0.0, "cars": 0}
                 for v in variants}
        totals = np.zeros(len(WIDTH_BINS))
        times = {}
        for key, boxes in items:
            bgr, s = frame(root, key)
            gt = [scale_box(b, s, s) for b in boxes]
            bins = [next(i for i, (lo, hi) in enumerate(WIDTH_BINS) if lo <= g[2] < hi) for g in gt]
            for b in bins:
                totals[b] += 1
            for name, thr in variants.items():
                if thr is None:
                    t0 = time.perf_counter()
                    plates = plate_detect(plate_net, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32),
                                          config.PLATE_CNN_THRESHOLD)
                    times["v2"] = times.get("v2", 0.0) + time.perf_counter() - t0
                    cars, zones = [], []
                else:
                    t = {} if thr != args.plate_thresholds[0] else times
                    cars, plates, zones = find_plates(car_net, plate_net, bgr, thr, t)
                st = stats[name]
                covers = [expand_box(b, ANON_MARGIN) for b, _ in plates] + zones
                for g, b in zip(gt, bins):
                    st["cov"][b] += any(inside_fraction(g, c) >= COVER_FRACTION for c in covers)
                st["fp"] += sum(all(iou(b, g) < 0.3 for g in gt) for b, _ in plates)
                st["zones"] += len(zones)
                st["zone_area"] += sum(z[2] * z[3] for z in zones) / (bgr.shape[0] * bgr.shape[1])
                st["cars"] += len(cars)
        n = len(items)
        print(f"\n{title}: {n} imágenes a {FRAME_LONG_SIDE} px · PC: " +
              " · ".join(f"{k} {1000 * v / n:.0f} ms" for k, v in times.items()))
        if totals.sum():
            print(f"  matrículas por ancho ({names}): {totals.astype(int).tolist()}")
        for name, st in stats.items():
            line = f"  {name:30s}"
            if totals.sum():
                per_bin = " · ".join(f"{c / max(1, t):.0%}" for c, t in zip(st["cov"], totals))
                line += f" tapadas {st['cov'].sum() / totals.sum():.1%} ({per_bin}) ·"
            line += f" {st['fp'] / n:.3f} FP/imagen"
            if st["cars"]:
                line += (f" · {st['cars'] / n:.1f} vehículos/imagen · zonas {st['zones'] / n:.2f}/imagen "
                         f"({100 * st['zone_area'] / n:.1f} % de la imagen)")
            print(line)


if __name__ == "__main__":
    main()
