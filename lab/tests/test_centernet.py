import numpy as np
import pytest

from anon.centernet import decode, make_targets

STRIDE = 8


def test_el_centro_vale_1_y_guarda_tamano_y_desplazamiento():
    heat, size, offset, mask = make_targets([(100, 60, 80, 20)], 40, 30, STRIDE)   # centro (140, 70)
    assert heat.shape == (30, 40) and size.shape == offset.shape == (2, 30, 40)
    assert heat[8, 17] == 1.0 and mask[8, 17] and mask.sum() == 1                # 140/8 = 17,5; 70/8 = 8,75
    assert size[:, 8, 17] == pytest.approx([np.log(10), np.log(2.5)])
    assert offset[:, 8, 17] == pytest.approx([0.5, 0.75])
    assert heat.max() == 1.0 and 0 < heat[8, 16] < 1                             # gaussiana alrededor


def test_la_gaussiana_es_alargada_como_la_matricula():
    heat, *_ = make_targets([(80, 80, 160, 32)], 60, 40, STRIDE)                 # centro en la celda (20, 12)
    assert heat[12, 22] > heat[14, 20]          # 2 celdas a un lado pesan más que 2 hacia abajo


def test_ida_y_vuelta():
    cajas = [(100, 60, 80, 20), (300.5, 200.25, 160, 36)]
    heat, size, offset, _ = make_targets(cajas, 64, 48, STRIDE)
    salida = decode(heat, size, offset, STRIDE, threshold=0.5)
    assert len(salida) == 2
    for (box, score), esperada in zip(sorted(salida), sorted(cajas)):
        assert score == 1.0
        assert box == pytest.approx(esperada, abs=1e-4)


def test_solo_los_maximos_locales_por_encima_del_umbral():
    heat = np.zeros((5, 6), np.float32)
    heat[1, 1], heat[1, 2] = 0.9, 0.6      # el 0,6 está al lado de un 0,9: no es máximo local
    heat[3, 4] = 0.4                       # máximo local, pero bajo el umbral
    size = np.zeros((2, 5, 6), np.float32)
    offset = np.full((2, 5, 6), 0.5, np.float32)
    salida = decode(heat, size, offset, STRIDE, threshold=0.5)
    assert [s for _, s in salida] == [pytest.approx(0.9)]
    assert len(decode(heat, size, offset, STRIDE, threshold=0.3)) == 2


def test_caso_compartido_con_la_app():
    # El mismo caso está en android/.../plates/CenterNetTest.kt.
    heat = np.zeros((4, 6), np.float32)
    heat[1, 2], heat[2, 4] = 0.8, 0.7
    size = np.zeros((2, 4, 6), np.float32)
    size[:, 1, 2] = np.log(4.0), np.log(1.0)        # 32 × 8 px
    size[:, 2, 4] = np.log(2.0), np.log(0.5)        # 16 × 4 px
    offset = np.zeros((2, 4, 6), np.float32)
    offset[:, 1, 2] = 0.5, 0.25
    offset[:, 2, 4] = 0.0, 1.0
    salida = decode(heat, size, offset, STRIDE, threshold=0.5)
    assert [b for b, _ in salida] == [pytest.approx((4.0, 6.0, 32.0, 8.0)), pytest.approx((24.0, 22.0, 16.0, 4.0))]
    assert [s for _, s in salida] == [pytest.approx(0.8), pytest.approx(0.7)]


def test_max_detections():
    heat = np.zeros((10, 10), np.float32)
    heat[::3, ::3] = np.linspace(0.6, 0.99, 16).reshape(4, 4)
    salida = decode(heat, np.zeros((2, 10, 10)), np.zeros((2, 10, 10)), STRIDE, 0.5, max_detections=5)
    assert len(salida) == 5 and salida[0][1] == pytest.approx(0.99)
