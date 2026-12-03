"""Matrículas buscadas dentro de los vehículos, en UC3M-LP test y en las fotos de COCO sin vehículos:
- la CNN sola en toda la imagen (v2);
- NanoDet + la CNN en el recorte de cada vehículo (anon/plate_search.py);
- con --single: una sola red con cabeza de vehículos (lab/train/plate_cnn.py), en una pasada sobre el fotograma.

Mismas métricas que lab/eval/plate_cnn_eval.py: tapadas (≥ 90 % dentro de alguna máscara, con el margen de la
app) y FP/imagen. Además, el tiempo de cada parte en el PC (en el móvil va en un hilo aparte).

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
from anon.centernet import decode  # noqa: E402
from anon.nanodet import detect_vehicles  # noqa: E402
from anon.plate_search import (car_crop, combine, combine_single, crop_scale, crop_size, from_crop,  # noqa: E402
                               small_vehicle_crops)
from eval.plate_cnn_eval import detect as plate_detect, network_input  # noqa: E402
from eval.plate_detect import ANON_MARGIN, COVER_FRACTION, WIDTH_BINS  # noqa: E402

FRAME_LONG_SIDE = 640          # el fotograma de la app


def find_plates(car_net, plate_net, bgr: np.ndarray, plate_threshold: float, times: dict):
    """Lo que hace la app en su hilo de matrículas: (vehículos, matrículas), en px de `bgr`."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t0 = time.perf_counter()
    cars = detect_vehicles(car_net, bgr)
    t1 = time.perf_counter()
    crop_plates = []
    for car, _ in cars[:config.PLATE_MAX_CROPS]:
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
    plates = combine(cars, crop_plates, full)
    for name, dt in (("NanoDet", t1 - t0), ("recortes", t2 - t1), ("imagen entera reducida", t3 - t2)):
        times[name] = times.get(name, 0.0) + dt
    return cars, plates


def find_plates_single(net, bgr: np.ndarray, car_threshold: float, times: dict):
    """Lo que hace la app con una sola red (matrículas + vehículos): (vehículos, matrículas) en px de `bgr`. Una
    pasada sobre el fotograma, y otra en el recorte ampliado de cada vehículo estrecho (anon/plate_search.py)."""
    t0 = time.perf_counter()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    net.setInput(network_input(rgb.astype(np.float32)))
    heat, size, offset, car_heat, car_size, car_offset = net.forward(
        ["heatmap", "size", "offset", "car_heatmap", "car_size", "car_offset"])
    t1 = time.perf_counter()
    found = decode(heat[0, 0], size[0], offset[0], config.PLATE_CNN_STRIDE,
                   min(config.PLATE_IN_CAR_THRESHOLD, config.PLATE_FULL_THRESHOLD))
    cars = decode(car_heat[0, 0], car_size[0], car_offset[0], config.VEHICLE_CNN_STRIDE, car_threshold)
    crop_plates = []
    for rect, size in small_vehicle_crops(cars, bgr.shape[1], bgr.shape[0]):
        crop = rgb[rect[1]:rect[3], rect[0]:rect[2]]
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR if size[0] > crop.shape[1] else cv2.INTER_AREA)
        net.setInput(network_input(crop.astype(np.float32)))
        h, s, o = net.forward(["heatmap", "size", "offset"])
        crop_plates += [(from_crop(b, rect, size), p)
                        for b, p in decode(h[0, 0], s[0], o[0], config.PLATE_CNN_STRIDE, config.VEHICLE_CROP_THRESHOLD)]
    t2 = time.perf_counter()
    plates = combine_single(cars, found, crop_plates)
    times["una red"] = times.get("una red", 0.0) + t1 - t0
    times["recortes de vehículos estrechos"] = times.get("recortes de vehículos estrechos", 0.0) + t2 - t1
    return cars, plates


def load(root: Path, json_name: str, split: str, key: str):
    data = json.loads((root / json_name).read_text(encoding="utf-8"))["images"]
    return [(k, [p["box"] for p in v.get(key, [])]) for k, v in sorted(data.items()) if k.startswith(split + "/")]


def frame(root: Path, key: str):
    bgr = cv2.imread(str(root / f"{key}.jpg"), cv2.IMREAD_COLOR)
    s = FRAME_LONG_SIDE / max(bgr.shape[:2])
    return cv2.resize(bgr, (round(bgr.shape[1] * s), round(bgr.shape[0] * s)), interpolation=cv2.INTER_AREA), s


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plate-thresholds", type=float, nargs="+",
                        default=[config.PLATE_IN_CAR_THRESHOLD, config.PLATE_CNN_THRESHOLD])
    parser.add_argument("--plate-model", type=Path, default=config.PLATE_CNN_ONNX,
                        help="la CNN de matrículas para la v2 y para NanoDet + recortes")
    parser.add_argument("--single", type=Path, help="una red con cabeza de vehículos (6 salidas)")
    parser.add_argument("--car-head-thresholds", type=float, nargs="+", default=[config.VEHICLE_HEAD_THRESHOLD])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    car_net = cv2.dnn.readNetFromONNX(str(config.NANODET_MODEL))
    plate_net = cv2.dnn.readNetFromONNX(str(args.plate_model))
    single = cv2.dnn.readNetFromONNX(str(args.single)) if args.single else None
    sets = [("UC3M-LP test", config.UC3M_LP_DIR, load(config.UC3M_LP_DIR, "annotations.json", "test", "plates")),
            ("COCO sin vehículos (test)", config.COCO_NEG_DIR,
             load(config.COCO_NEG_DIR, "negatives.json", "test", "plates"))]
    names = " · ".join(f"{lo}–{hi if hi < 10_000 else '…'}" for lo, hi in WIDTH_BINS)
    for title, root, items in sets:
        items = items[:args.limit] if args.limit else items
        variants = {"v2: toda la imagen a 640": None} | {f"NanoDet, matrícula ≥ {t}": t
                                                          for t in args.plate_thresholds}
        if single is not None:
            variants |= {f"una red, vehículo ≥ {c}": ("single", c) for c in args.car_head_thresholds}
        stats = {v: {"cov": np.zeros(len(WIDTH_BINS)), "fp": 0, "cars": 0, "in_car": 0}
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
                    cars = []
                elif isinstance(thr, tuple):
                    t = {} if thr[1] != args.car_head_thresholds[0] else times
                    cars, plates = find_plates_single(single, bgr, thr[1], t)
                else:
                    t = {} if thr != args.plate_thresholds[0] else times
                    cars, plates = find_plates(car_net, plate_net, bgr, thr, t)
                st = stats[name]
                covers = [expand_box(b, ANON_MARGIN) for b, _ in plates]
                for g, b in zip(gt, bins):
                    st["cov"][b] += any(inside_fraction(g, c) >= COVER_FRACTION for c in covers)
                st["fp"] += sum(all(iou(b, g) < 0.3 for g in gt) for b, _ in plates)
                st["cars"] += len(cars)
                st["in_car"] += sum(any(inside_fraction(g, c) >= config.PLATE_IN_CAR_FRACTION for c, _ in cars)
                                    for g in gt)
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
                line += f" · {st['cars'] / n:.1f} vehículos/imagen"
                if totals.sum():
                    line += f" ({st['in_car'] / totals.sum():.0%} de las matrículas dentro de uno)"
            print(line)


if __name__ == "__main__":
    main()
