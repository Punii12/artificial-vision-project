"""Que el script de prueba con la webcam no se rompa (sin abrir ventanas ni cámara)."""

import numpy as np

from anon import config
from explore.yunet_webcam import anonymize, create_detector, detect_faces


def test_sin_caras_no_detecta_ni_toca_la_imagen():
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    detections = detect_faces(create_detector(), frame, long_side=320)
    assert detections == []
    anonymize(frame, detections)
    assert (frame == 128).all()


def test_anonymize_pixela_la_caja_con_margen():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    original = frame.copy()
    caja = (300.0, 200.0, 40.0, 40.0)
    m = round(config.ANON_MARGIN * 40)                 # con margen 0,15 → (294, 194, 52, 52)
    top, bottom, left, right = 200 - m, 240 + m, 300 - m, 340 + m
    anonymize(frame, [(caja, 0.9, np.zeros((5, 2)))])
    assert not (frame[top:bottom, left:right] == original[top:bottom, left:right]).all()
    assert (frame[:top] == original[:top]).all()
    assert (frame[bottom:] == original[bottom:]).all()
    assert (frame[:, :left] == original[:, :left]).all()
    assert (frame[:, right:] == original[:, right:]).all()
