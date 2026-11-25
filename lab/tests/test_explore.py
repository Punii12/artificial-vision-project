"""Que el script de prueba con la webcam no se rompa (sin abrir ventanas ni cámara)."""

import numpy as np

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
    caja = (300.0, 200.0, 40.0, 40.0)                  # con margen 0,25 → (290, 190, 60, 60)
    anonymize(frame, [(caja, 0.9, np.zeros((5, 2)))])
    assert not (frame[190:250, 290:350] == original[190:250, 290:350]).all()
    assert (frame[:190] == original[:190]).all()
    assert (frame[250:] == original[250:]).all()
