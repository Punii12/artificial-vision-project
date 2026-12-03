"""Utilidades de cajas. Gemelo de android/.../geom/Geometry.kt: mismas fórmulas y mismos casos de test.

Una caja es una tupla (x, y, w, h) en coordenadas continuas de píxel.
Un rectángulo de píxeles es (left, top, right, bottom), con right y bottom excluidos.
"""

import math


def round_half_up(v: float) -> int:
    """Como Float.roundToInt() de Kotlin (los empates suben). El round() de Python redondea al par."""
    return math.floor(v + 0.5)


def scale_box(box, sx: float, sy: float):
    x, y, w, h = box
    return (x * sx, y * sy, w * sx, h * sy)


def expand_box(box, margin: float):
    """Amplía cada lado `margin` veces el tamaño de la caja: 0,25 → 1,5× de ancho y de alto."""
    x, y, w, h = box
    return (x - margin * w, y - margin * h, w * (1 + 2 * margin), h * (1 + 2 * margin))


def iou(a, b) -> float:
    """Intersección sobre unión, en [0, 1]. 0 si no se solapan (tocarse por un borde no cuenta)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter)


def inside_fraction(inner, outer) -> float:
    """Fracción del área de `inner` que cae dentro de `outer`, en [0, 1]."""
    ix = min(inner[0] + inner[2], outer[0] + outer[2]) - max(inner[0], outer[0])
    iy = min(inner[1] + inner[3], outer[1] + outer[3]) - max(inner[1], outer[1])
    return ix * iy / (inner[2] * inner[3]) if ix > 0 and iy > 0 else 0.0


def pixel_rect(box, image_w: int, image_h: int):
    """Rectángulo de píxeles que contiene la caja, redondeando HACIA FUERA y recortado a la imagen.

    Devuelve None si queda vacío.
    """
    x, y, w, h = box
    left = max(0, math.floor(x))
    top = max(0, math.floor(y))
    right = min(image_w, math.ceil(x + w))
    bottom = min(image_h, math.ceil(y + h))
    if right > left and bottom > top:
        return (left, top, right, bottom)
    return None


def detection_size(frame_w: int, frame_h: int, long_side: int):
    """Tamaño (w, h) de la imagen de detección: el lado largo pasa a `long_side`. Nunca amplía."""
    scale = min(1.0, long_side / max(frame_w, frame_h))
    return (max(1, round_half_up(frame_w * scale)), max(1, round_half_up(frame_h * scale)))


def block_counts(w: int, h: int, blocks: int, min_block: float):
    """Bloques (nx, ny) para pixelar w×h con bloques casi cuadrados y `blocks` en el lado largo.

    Si así los bloques medirían menos de `min_block` píxeles (caras lejanas), se usan bloques de
    `min_block` y, por tanto, menos bloques: el pixelado se hace más grueso, nunca más fino.
    """
    block = max(max(w, h) / blocks, min_block)
    nx = min(max(1, round_half_up(w / block)), w)
    ny = min(max(1, round_half_up(h / block)), h)
    return (nx, ny)
