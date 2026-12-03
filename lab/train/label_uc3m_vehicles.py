"""Etiqueta los vehículos de UC3M-LP con NanoDet (el "profesor"), para entrenar la cabeza de vehículos de la CNN
de matrículas. UC3M-LP solo anota las matrículas.

Por imagen (a 640 px, como el fotograma de la app):
- los vehículos de NanoDet con puntuación ≥ VEHICLE_TEACHER_THRESHOLD;
- y, por cada matrícula anotada que no cae dentro de ninguno de ellos, un vehículo inferido a su alrededor con
  las proporciones medidas en UC3M-LP: la matrícula ocupa VEHICLE_FROM_PLATE_W del ancho del vehículo y
  VEHICLE_FROM_PLATE_H de su alto, centrada a lo ancho y a VEHICLE_FROM_PLATE_CY de su altura. Son sobre todo
  coches tan cercanos que NanoDet no los ve enteros: justo donde la red debe aprender que hay un vehículo.

Escribe data/uc3m-lp/vehicles.json: por imagen, las cajas (x, y, w, h) en px de la imagen guardada (1280) y
cuántas son inferidas.

Uso, desde la raíz del repo:
    .venv/Scripts/python -I -X utf8 lab/train/label_uc3m_vehicles.py
"""

import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # para importar anon/

from anon import config  # noqa: E402
from anon.boxes import inside_fraction, scale_box  # noqa: E402
from anon.nanodet import detect_vehicles  # noqa: E402

TEACHER_LONG_SIDE = 640       # NanoDet ve la foto como la vería en el móvil


def vehicle_from_plate(plate, image_w: float, image_h: float):
    """Vehículo inferido alrededor de una matrícula (x, y, w, h), recortado a la imagen."""
    px, py, pw, ph = plate
    w, h = pw / config.VEHICLE_FROM_PLATE_W, ph / config.VEHICLE_FROM_PLATE_H
    x, y = px + pw / 2 - 0.5 * w, py + ph / 2 - config.VEHICLE_FROM_PLATE_CY * h
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(image_w, x + w), min(image_h, y + h)
    return (x0, y0, x1 - x0, y1 - y0)


def label(net, bgr, plates) -> tuple:
    """(vehículos en px de `bgr`, cuántos son inferidos)."""
    h, w = bgr.shape[:2]
    s = TEACHER_LONG_SIDE / max(h, w)
    small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    cars = [scale_box(b, 1 / s, 1 / s) for b, _ in detect_vehicles(net, small, config.VEHICLE_TEACHER_THRESHOLD)]
    inferred = [vehicle_from_plate(p, w, h) for p in plates
                if not any(inside_fraction(p, c) >= config.PLATE_IN_CAR_FRACTION for c in cars)]
    return cars + inferred, len(inferred)


def main():
    net = cv2.dnn.readNetFromONNX(str(config.NANODET_MODEL))
    data = json.loads((config.UC3M_LP_DIR / "annotations.json").read_text(encoding="utf-8"))["images"]
    out, n_cars, n_inferred = {}, 0, 0
    for key, entry in sorted(data.items()):
        bgr = cv2.imread(str(config.UC3M_LP_DIR / f"{key}.jpg"), cv2.IMREAD_COLOR)
        cars, inferred = label(net, bgr, [p["box"] for p in entry["plates"]])
        out[key] = {"vehicles": [[round(v, 1) for v in c] for c in cars], "inferred": inferred}
        n_cars += len(cars)
        n_inferred += inferred
    path = config.UC3M_LP_DIR / "vehicles.json"
    path.write_text(json.dumps({"teacher": "NanoDet-Plus (opencv_zoo)", "threshold": config.VEHICLE_TEACHER_THRESHOLD,
                                "images": out}, indent=1), encoding="utf-8")
    print(f"{len(out)} imágenes · {n_cars} vehículos ({n_inferred} inferidos de una matrícula) → {path}")


if __name__ == "__main__":
    main()
