"""Dónde buscar matrículas y qué tapar, a partir de los vehículos (rama matriculas-coches).

Las redes quedan fuera: aquí solo está la geometría y la combinación, para poder testearla sin modelos.

Dos formas de encontrar los vehículos:
- Con la cabeza de vehículos de la propia CNN de matrículas: es la que usa la app. Una pasada sobre el
  fotograma da vehículos y matrículas; después, los vehículos estrechos (< VEHICLE_CROP_MAX_WIDTH) se recortan
  y amplían ×PLATE_CROP_UPSCALE para buscar sus matrículas pequeñas (small_vehicle_crops); y combine_single lo
  junta, mirando "dentro del vehículo" con su caja ampliada VEHICLE_GATE_MARGIN, porque la cabeza da cajas algo
  cortas. Su gemelo es android/.../detect/PlateSearch.kt (Kotlin puro; mismos casos de test).
- Con NanoDet, la primera versión de la rama. En lab/ queda para comparar (lab/eval/plate_cars_eval.py):
  1. vehículos con NanoDet (puntuación ≥ CAR_SCORE_THRESHOLD);
  2. la CNN en el recorte de cada vehículo (los PLATE_MAX_CROPS más seguros, ampliado PLATE_CROP_MARGIN por
     lado y reescalado ×PLATE_CROP_UPSCALE sin pasar de PLATE_CROP_MAX_SIDE), con PLATE_IN_CAR_THRESHOLD;
     se quedan las que caen dentro de algún vehículo (≥ PLATE_IN_CAR_FRACTION de su área);
  3. la imagen entera a PLATE_FULL_LONG_SIDE, aceptando solo puntuaciones ≥ PLATE_FULL_THRESHOLD (coches tan
     cercanos que NanoDet no los ve enteros);
  4. se juntan con NMS (una misma matrícula puede salir en 2 y en 3).

Hubo una "zona probable" (tapar la franja de la matrícula de un vehículo cercano en el que no se encontraba):
se quitó el 2026-12-03. En UC3M-LP no tapaba ninguna matrícula más y en el móvil salía enorme y se deslizaba
por la carrocería (ver docs/TASKS.md, H5).
"""

from anon import config
from anon.boxes import expand_box, inside_fraction, pixel_rect, round_half_up
from anon.nms import nms


def car_crop(car, frame_w: int, frame_h: int, margin: float = None):
    """Rectángulo de píxeles (left, top, right, bottom) que se recorta para un vehículo, o None si queda vacío.
    `margin`: por defecto, PLATE_CROP_MARGIN (con NanoDet)."""
    return pixel_rect(expand_box(car, config.PLATE_CROP_MARGIN if margin is None else margin), frame_w, frame_h)


def crop_scale(w: int, h: int) -> float:
    """Factor con el que se reescala un recorte de w×h antes de pasarlo a la CNN."""
    return min(config.PLATE_CROP_UPSCALE, config.PLATE_CROP_MAX_SIDE / max(w, h))


def crop_size(rect, scale: float) -> tuple:
    """Tamaño (w, h) del recorte reescalado; None si es tan pequeño que no puede tener una matrícula legible."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    if min(w, h) < config.PLATE_CROP_MIN_SIDE:
        return None
    return max(1, round_half_up(w * scale)), max(1, round_half_up(h * scale))


def from_crop(box, rect, size):
    """Caja hallada en el recorte reescalado a `size` → px del fotograma."""
    sx, sy = size[0] / (rect[2] - rect[0]), size[1] / (rect[3] - rect[1])
    return (rect[0] + box[0] / sx, rect[1] + box[1] / sy, box[2] / sx, box[3] / sy)


def in_some_car(box, cars, gate_margin: float = 0.0) -> bool:
    return any(inside_fraction(box, expand_box(c, gate_margin)) >= config.PLATE_IN_CAR_FRACTION for c, _ in cars)


def small_vehicle_crops(cars, frame_w: int, frame_h: int) -> list:
    """[(rectángulo del recorte, tamaño reescalado)] de los vehículos estrechos (< VEHICLE_CROP_MAX_WIDTH), los
    PLATE_MAX_CROPS primeros de `cars` (vienen de más a menos seguros)."""
    out = []
    for car, _ in cars[:config.PLATE_MAX_CROPS]:
        if car[2] >= config.VEHICLE_CROP_MAX_WIDTH:
            continue
        rect = car_crop(car, frame_w, frame_h, config.VEHICLE_CROP_MARGIN)
        size = crop_size(rect, crop_scale(rect[2] - rect[0], rect[3] - rect[1])) if rect else None
        if size is not None:
            out.append((rect, size))
    return out


def combine_single(cars, plates, crop_plates=()):
    """Una sola red. `cars` (≥ VEHICLE_HEAD_THRESHOLD) y `plates` (≥ min(PLATE_IN_CAR_THRESHOLD,
    PLATE_FULL_THRESHOLD)) salen de la pasada sobre el fotograma; `crop_plates`, de los recortes de los
    vehículos estrechos, ya en px del fotograma. Una matrícula cuenta si está dentro de un vehículo (con su caja
    ampliada VEHICLE_GATE_MARGIN) y pasa PLATE_IN_CAR_THRESHOLD (VEHICLE_CROP_THRESHOLD si sale de un recorte),
    o en cualquier sitio si pasa PLATE_FULL_THRESHOLD."""
    in_car = [p for p in plates if p[1] >= config.PLATE_IN_CAR_THRESHOLD]
    in_car += [p for p in crop_plates if p[1] >= config.VEHICLE_CROP_THRESHOLD]
    return combine(cars, in_car, plates, config.VEHICLE_GATE_MARGIN)


def combine(cars, crop_plates, full_plates, gate_margin: float = 0.0):
    """Matrículas [(caja, puntuación)] que tapar, a partir de:
    - cars: los vehículos que cuentan [(caja, puntuación)], ya filtrados por su umbral (NanoDet o la cabeza de
      vehículos de la CNN, cada uno con el suyo);
    - crop_plates: matrículas halladas en los recortes, ya en px del fotograma [(caja, puntuación)];
    - full_plates: matrículas halladas en la imagen entera [(caja, puntuación)].
    Las puntuaciones de las matrículas ya pasan el umbral de la CNN; aquí se aplican los demás."""
    plates = [p for p in crop_plates if in_some_car(p[0], cars, gate_margin)]
    plates += [p for p in full_plates if p[1] >= config.PLATE_FULL_THRESHOLD]
    keep = nms([b for b, _ in plates], [s for _, s in plates], config.PLATE_MERGE_NMS_IOU)
    return [plates[i] for i in keep]
