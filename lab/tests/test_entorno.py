"""Comprobaciones mínimas del entorno: si fallan, nada de lo demás tiene sentido."""

import tomllib

import cv2
import numpy as np

from anon import config


def test_opencv_misma_version_que_la_app():
    # lab/ y la app deben usar el mismo OpenCV, porque YuNet (y más adelante Haar y HOG)
    # tienen que comportarse igual en el PC y en el móvil.
    with open(config.REPO_ROOT / "android" / "gradle" / "libs.versions.toml", "rb") as f:
        version_app = tomllib.load(f)["versions"]["opencv"]
    assert cv2.__version__.split(".")[:2] == version_app.split(".")[:2]


def test_yunet_carga_y_no_ve_caras_en_una_imagen_lisa():
    assert config.YUNET_MODEL.is_file()
    ancho, alto = 320, 240
    detector = cv2.FaceDetectorYN.create(str(config.YUNET_MODEL), "", (ancho, alto))
    imagen = np.full((alto, ancho, 3), 128, dtype=np.uint8)
    _, caras = detector.detect(imagen)
    assert caras is None or len(caras) == 0
