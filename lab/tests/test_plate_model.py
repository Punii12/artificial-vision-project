"""El modelo exportado (models/plate_hog_svm.json) puntúa igual con nuestro HOG que con cv2.HOGDescriptor, que
es lo que usará la app (setSVMDetector). Se salta si aún no se ha entrenado (lab/train/train_plate_svm.py)."""

import json

import cv2
import numpy as np
import pytest

from anon import config
from anon.hog import PLATE, hog

pytestmark = pytest.mark.skipif(not config.PLATE_MODEL.exists(), reason="sin models/plate_hog_svm.json")


def modelo():
    return json.loads(config.PLATE_MODEL.read_text(encoding="utf-8"))


def test_el_modelo_lleva_su_geometria_y_el_formato_de_setsvmdetector():
    m = modelo()
    assert (m["win"], m["block"], m["stride"], m["cell"], m["nbins"]) == (
        list(PLATE.win), list(PLATE.block), list(PLATE.stride), list(PLATE.cell), PLATE.nbins)
    assert len(m["detector"]) == PLATE.size + 1          # [w…, b]


def test_la_puntuacion_coincide_con_cv2():
    m = modelo()
    w, b = np.array(m["detector"][:-1], np.float32), m["detector"][-1]
    d = cv2.HOGDescriptor(*PLATE.cv2_args())
    d.setSVMDetector(np.array(m["detector"], np.float32))
    rng = np.random.default_rng(0)
    for _ in range(20):
        ventana = cv2.GaussianBlur(rng.integers(0, 256, (24, 112), dtype=np.uint8), (0, 0), 1.5)
        nuestra = float(hog(ventana) @ w + b)
        _, pesos = d.detect(ventana, hitThreshold=-1e9)      # una sola posición: la ventana entera
        # La pequeña diferencia del HOG (el atan2 aproximado de OpenCV, < 1e-3 por componente) se nota poco.
        assert nuestra == pytest.approx(float(np.ravel(pesos)[0]), abs=1e-2)
