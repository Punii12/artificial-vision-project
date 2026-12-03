"""NanoDet (anon/nanodet.py): letterbox, rejilla y decodificación con salidas sintéticas, y el modelo real
cargando con OpenCV DNN. El caso compartido está también en android/.../detect/NanoDetTest.kt."""

import cv2
import numpy as np
import pytest

from anon import config
from anon.nanodet import (REG_MAX, STRIDES, Letterbox, anchor_points, decode, detect_vehicles, letterbox_params,
                          network_input, split_outputs, unletterbox)

SIDE = 416
BINS = REG_MAX + 1


def salidas_vacias():
    """Por nivel: puntuaciones a 0 y distancias uniformes (esperanza 3,5 pasos)."""
    return [(np.zeros(((SIDE // s) ** 2, 80), np.float32), np.zeros(((SIDE // s) ** 2, 4 * BINS), np.float32))
            for s in STRIDES]


def distancia(pasos: int) -> np.ndarray:
    """Logits de una distribución casi toda en `pasos`."""
    d = np.full(BINS, -20.0, np.float32)
    d[pasos] = 20.0
    return d


def test_letterbox_de_un_fotograma_apaisado():
    lb, nw, nh = letterbox_params(640, 480, SIDE)
    assert (nw, nh) == (416, 312)
    assert lb == Letterbox(0.65, 0, 52)
    lb, nw, nh = letterbox_params(480, 640, SIDE)          # en vertical
    assert (nw, nh, lb.left, lb.top) == (312, 416, 52, 0)


def test_la_entrada_lleva_bandas_y_la_imagen_normalizada():
    blob, lb = network_input(np.full((480, 640, 3), 255, np.uint8), SIDE)
    assert blob.shape == (1, 3, SIDE, SIDE) and blob.dtype == np.float32
    banda = blob[0, :, 10, 200]                            # fila 10: banda de arriba (negro normalizado)
    imagen = blob[0, :, 200, 200]
    assert banda == pytest.approx((0 - np.array([103.53, 116.28, 123.675])) / np.array([57.375, 57.12, 58.395]))
    assert imagen == pytest.approx((255 - np.array([103.53, 116.28, 123.675])) / np.array([57.375, 57.12, 58.395]))


def test_ida_y_vuelta_del_letterbox():
    lb, _, _ = letterbox_params(640, 480, SIDE)
    caja = (100.0, 80.0, 200.0, 120.0)
    en_red = (caja[0] * lb.scale + lb.left, caja[1] * lb.scale + lb.top, caja[2] * lb.scale, caja[3] * lb.scale)
    assert unletterbox(en_red, lb, 640, 480) == pytest.approx(caja)
    # Lo que se sale de la imagen (por las bandas) se recorta.
    assert unletterbox((-10.0, 0.0, 50.0, 60.0), lb, 640, 480) == pytest.approx((0, 0, 40 / 0.65, 8 / 0.65))


def test_rejilla_en_orden_de_filas():
    pts = anchor_points(SIDE, 8)
    assert pts.shape == (52 * 52, 2)
    assert pts[0] == pytest.approx((3.5, 3.5))
    assert pts[1] == pytest.approx((11.5, 3.5))             # la x avanza primero
    assert pts[52] == pytest.approx((3.5, 11.5))
    assert anchor_points(SIDE, 32)[0] == pytest.approx((15.5, 15.5))


def test_solo_cuentan_las_clases_de_vehiculo():
    levels = salidas_vacias()
    levels[0][0][100, 0] = 0.99                             # persona: no es un vehículo
    assert decode(levels, SIDE, (2, 3, 5, 7), 0.2) == []
    levels[0][0][100, 7] = 0.4                              # camión
    (caja, score, clase), = decode(levels, SIDE, (2, 3, 5, 7), 0.2)
    assert (score, clase) == (pytest.approx(0.4), 7)


def test_caso_compartido_con_la_app():
    # El mismo caso está en android/.../detect/NanoDetTest.kt.
    levels = salidas_vacias()
    # Paso 8, fila 2, columna 3 → punto (27,5; 19,5); coche con 0,9; distancias 1, 2, 3 y 4 pasos.
    i = 2 * 52 + 3
    levels[0][0][i, 2] = 0.9
    levels[0][1][i] = np.concatenate([distancia(1), distancia(2), distancia(3), distancia(4)])
    # Paso 32, fila 1, columna 0 → punto (15,5; 47,5); moto con 0,5; distancias uniformes (3,5 pasos = 112 px).
    levels[2][0][13, 3] = 0.5
    salida = decode(levels, SIDE, (2, 3, 5, 7), 0.3)
    assert len(salida) == 2
    (b1, s1, c1), (b2, s2, c2) = salida
    assert b1 == pytest.approx((27.5 - 8, 19.5 - 16, 8 + 24, 16 + 32), abs=1e-3)
    assert (s1, c1) == (pytest.approx(0.9), 2)
    assert b2 == pytest.approx((15.5 - 112, 47.5 - 112, 224, 224), abs=1e-3)
    assert (s2, c2) == (pytest.approx(0.5), 3)


def test_split_outputs_reconoce_cada_nivel_por_su_forma():
    levels = salidas_vacias()
    outs = [levels[2][1][None], levels[0][0][None], levels[1][1][None], levels[2][0][None], levels[0][1][None],
            levels[1][0][None]]                             # desordenadas, con la dimensión de lote
    for (cls, reg), (cls0, reg0) in zip(split_outputs(outs, SIDE), levels):
        assert cls.shape == cls0.shape and reg.shape == reg0.shape
    with pytest.raises(ValueError):
        split_outputs(outs[:5], SIDE)


def test_el_modelo_carga_y_no_ve_vehiculos_en_una_imagen_lisa():
    assert config.NANODET_MODEL.is_file()
    net = cv2.dnn.readNetFromONNX(str(config.NANODET_MODEL))
    assert detect_vehicles(net, np.full((480, 640, 3), 128, np.uint8)) == []
