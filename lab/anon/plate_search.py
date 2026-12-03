"""Dónde buscar matrículas y qué tapar, a partir de los vehículos (rama matriculas-coches).

Gemelo de android/.../detect/PlateSearch.kt (Kotlin puro; mismos casos de test). Las redes (NanoDet y la CNN
de matrículas) quedan fuera: aquí solo está la geometría y la combinación, para poder testearla sin modelos.

Por fotograma:
1. Vehículos con NanoDet (puntuación ≥ CAR_SCORE_THRESHOLD).
2. En el recorte de cada vehículo (ampliado PLATE_CROP_MARGIN por lado, y reescalado ×PLATE_CROP_UPSCALE sin
   pasar de PLATE_CROP_MAX_SIDE), la CNN de matrículas con su umbral normal. Se quedan las que caen dentro de
   algún vehículo (≥ PLATE_IN_CAR_FRACTION de su área).
3. La imagen entera a PLATE_FULL_LONG_SIDE, aceptando solo puntuaciones ≥ PLATE_FULL_THRESHOLD: los coches
   tan cercanos que NanoDet no los ve enteros. El texto y los teclados no llegan a esa puntuación.
4. Se juntan con NMS (una misma matrícula puede salir en 2 y en 3).
5. Zona probable (fail-closed): un vehículo seguro (≥ CAR_ZONE_THRESHOLD) y cercano (≥ CAR_ZONE_MIN_WIDTH de
   ancho) sin ninguna matrícula dentro tapa la franja donde suele estar.
"""

from anon import config
from anon.boxes import expand_box, inside_fraction, pixel_rect, round_half_up
from anon.nms import nms

def car_crop(car, frame_w: int, frame_h: int):
    """Rectángulo de píxeles (left, top, right, bottom) que se recorta para un vehículo, o None si queda vacío."""
    return pixel_rect(expand_box(car, config.PLATE_CROP_MARGIN), frame_w, frame_h)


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


def plate_zone(car):
    """La franja del vehículo donde suele estar la matrícula."""
    x, y, w, h = car
    return (x + config.PLATE_ZONE_X0 * w, y + config.PLATE_ZONE_Y0 * h,
            (config.PLATE_ZONE_X1 - config.PLATE_ZONE_X0) * w, (config.PLATE_ZONE_Y1 - config.PLATE_ZONE_Y0) * h)


def in_some_car(box, cars) -> bool:
    return any(s >= config.CAR_SCORE_THRESHOLD and inside_fraction(box, c) >= config.PLATE_IN_CAR_FRACTION
               for c, s in cars)


def combine(cars, crop_plates, full_plates):
    """(matrículas [(caja, puntuación)], zonas [caja]) a partir de:
    - cars: vehículos [(caja, puntuación)];
    - crop_plates: matrículas halladas en los recortes, ya en px del fotograma [(caja, puntuación)];
    - full_plates: matrículas halladas en la imagen entera [(caja, puntuación)].
    Las puntuaciones de las matrículas ya pasan el umbral de la CNN; aquí se aplican los demás."""
    plates = [p for p in crop_plates if in_some_car(p[0], cars)]
    plates += [p for p in full_plates if p[1] >= config.PLATE_FULL_THRESHOLD]
    keep = nms([b for b, _ in plates], [s for _, s in plates], config.PLATE_MERGE_NMS_IOU)
    plates = [plates[i] for i in keep]
    zones = [plate_zone(c) for c, s in cars
             if s >= config.CAR_ZONE_THRESHOLD and c[2] >= config.CAR_ZONE_MIN_WIDTH
             and not any(inside_fraction(b, c) >= config.PLATE_IN_CAR_FRACTION for b, _ in plates)]
    return plates, zones
