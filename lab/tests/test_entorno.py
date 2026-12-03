"""Comprobaciones mínimas del entorno: si fallan, nada de lo demás tiene sentido."""

import re
import tomllib

import cv2
import numpy as np
import pytest

from anon import config


def test_opencv_misma_version_que_la_app():
    # lab/ y la app deben usar el mismo OpenCV, porque YuNet (y más adelante Haar y HOG)
    # tienen que comportarse igual en el PC y en el móvil.
    with open(config.REPO_ROOT / "android" / "gradle" / "libs.versions.toml", "rb") as f:
        version_app = tomllib.load(f)["versions"]["opencv"]
    assert cv2.__version__.split(".")[:2] == version_app.split(".")[:2]


CONFIG_KT = config.REPO_ROOT / "android" / "app" / "src" / "main" / "java" / "dev" / "outis" / "Config.kt"
COMPARTIDOS = {
    "DETECT_LONG_SIDE", "DETECT_LONG_SIDE_OPTIONS", "YUNET_SCORE_THRESHOLD", "YUNET_NMS_THRESHOLD",
    "YUNET_TOP_K", "ANON_MARGIN", "PIXELATE_BLOCKS", "PIXELATE_MIN_BLOCK_PX",
    "HAAR_SCALE_FACTOR", "HAAR_MIN_NEIGHBORS", "CLASSIC_NMS_IOU",
    "MOTION_LONG_SIDE", "ORB_FEATURES", "MATCH_RATIO", "RANSAC_REPROJ_PX", "MOTION_MIN_INLIERS",
    "MOTION_MASK_MARGIN", "MOTION_MAX_SCALE_CHANGE", "MOTION_MAX_PERSPECTIVE",
    "PLATE_CNN_STRIDE", "PLATE_CNN_THRESHOLD",
    "VEHICLE_CNN_STRIDE", "VEHICLE_HEAD_THRESHOLD", "PLATE_FULL_THRESHOLD", "PLATE_MERGE_NMS_IOU",
    "PLATE_IN_CAR_FRACTION", "PLATE_IN_CAR_THRESHOLD", "VEHICLE_GATE_MARGIN", "VEHICLE_CROP_MAX_WIDTH",
    "VEHICLE_CROP_MARGIN", "VEHICLE_CROP_THRESHOLD", "PLATE_CROP_UPSCALE", "PLATE_CROP_MAX_SIDE",
    "PLATE_CROP_MIN_SIDE", "PLATE_MAX_CROPS", "SFACE_COSINE_THRESHOLD",
}


def parametros_de_config_kt():
    texto = CONFIG_KT.read_text(encoding="utf-8")
    valores = {nombre: float(v) for nombre, v in re.findall(r"const val (\w+) = ([0-9.]+)f?\b", texto)}
    for nombre, lista in re.findall(r"val (\w+) = intArrayOf\(([^)]*)\)", texto):
        valores[nombre] = tuple(int(v) for v in lista.split(","))
    return valores


def test_config_py_y_config_kt_coinciden():
    # CLAUDE.md §9: mismos nombres en los dos lados cuando el parámetro existe en ambos.
    kt = parametros_de_config_kt()
    comunes = {n for n in kt if hasattr(config, n)}
    assert COMPARTIDOS <= comunes, f"Faltan en algún lado: {COMPARTIDOS - comunes}"
    for nombre in comunes:
        assert getattr(config, nombre) == pytest.approx(kt[nombre]), nombre


def test_yunet_carga_y_no_ve_caras_en_una_imagen_lisa():
    assert config.YUNET_MODEL.is_file()
    ancho, alto = 320, 240
    detector = cv2.FaceDetectorYN.create(str(config.YUNET_MODEL), "", (ancho, alto))
    imagen = np.full((alto, ancho, 3), 128, dtype=np.uint8)
    _, caras = detector.detect(imagen)
    assert caras is None or len(caras) == 0
