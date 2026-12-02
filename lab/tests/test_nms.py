import cv2
import numpy as np

from anon.nms import nms

# Los mismos casos están en android/.../detect/NmsTest.kt: las dos implementaciones deben coincidir.
A = (0, 0, 10, 10)
B = (1, 1, 10, 10)        # IoU con A = 81 / 119 ≈ 0,68
C = (20, 20, 10, 10)      # no toca a nadie
D = (5, 0, 10, 10)        # IoU con A = 50 / 150 = 1/3


def test_nms_quita_la_solapada_de_menos_puntuacion():
    assert nms([A, B, C], [0.9, 0.8, 0.7], 0.3) == [0, 2]


def test_nms_devuelve_de_mayor_a_menor_puntuacion():
    assert nms([C, B, A], [0.7, 0.8, 0.9], 0.3) == [2, 0]


def test_nms_el_umbral_es_estricto():
    assert nms([A, D], [0.9, 0.8], 0.3) == [0]        # 1/3 > 0,3: se quita
    assert nms([A, D], [0.9, 0.8], 0.4) == [0, 1]     # 1/3 ≤ 0,4: se queda


def test_nms_con_empate_gana_la_primera():
    assert nms([B, A], [0.5, 0.5], 0.3) == [0]


def test_nms_sin_cajas():
    assert nms([], [], 0.3) == []


def test_nms_igual_que_cv2_con_cajas_aleatorias():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = 40
        xy = rng.uniform(0, 200, (n, 2))
        wh = rng.uniform(10, 60, (n, 2))
        boxes = [tuple(b) for b in np.hstack([xy, wh])]
        scores = list(rng.uniform(0.01, 1, n))
        esperado = cv2.dnn.NMSBoxes([list(b) for b in boxes], scores, 0.0, 0.3)
        assert nms(boxes, scores, 0.3) == list(np.ravel(esperado))
