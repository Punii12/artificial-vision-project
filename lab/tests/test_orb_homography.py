"""Movimiento de la cámara (anon/orb_homography.py) con escenas sintéticas y homografías conocidas."""

import cv2
import numpy as np
import pytest

from anon import config
from anon.orb_homography import IDENTITY, apply_homography, box_mask, estimate_motion, is_plausible, ratio_test

PARAMS = dict(
    n_features=config.ORB_FEATURES, ratio=config.MATCH_RATIO, ransac_px=config.RANSAC_REPROJ_PX,
    min_inliers=config.MOTION_MIN_INLIERS, mask_margin=config.MOTION_MASK_MARGIN,
    max_scale_change=config.MOTION_MAX_SCALE_CHANGE, max_perspective=config.MOTION_MAX_PERSPECTIVE,
)


def escena(h=320, w=320, semilla=0):
    """Textura con esquinas (rectángulos y círculos de varios grises sobre ruido suave): ORB necesita esquinas."""
    rng = np.random.default_rng(semilla)
    ruido = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 4)
    img = cv2.normalize(ruido, None, 60, 190, cv2.NORM_MINMAX).astype(np.uint8)
    for _ in range(60):
        x, y = (int(v) for v in rng.integers(0, [w, h]))
        color = int(rng.integers(0, 256))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(6, 30)), y + int(rng.integers(6, 30))), color, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(3, 12)), color, -1)
    return img


def movimiento(grados, escala, tx, ty, centro=(160, 160), p=(0.0, 0.0)):
    """Homografía de cámara: giro y zoom alrededor del centro, traslación y algo de perspectiva."""
    A = np.vstack([cv2.getRotationMatrix2D(centro, grados, escala), [0, 0, 1]])
    A[0, 2] += tx
    A[1, 2] += ty
    A[2, 0], A[2, 1] = p
    return A


def rejilla(lo=60, hi=260, n=9):
    xs, ys = np.meshgrid(np.linspace(lo, hi, n), np.linspace(lo, hi, n))
    return np.column_stack([xs.ravel(), ys.ravel()])


# --- Piezas sueltas ---

def test_apply_homography_igual_que_cv2():
    H = movimiento(4, 1.03, 5, -3, p=(1e-4, -2e-4))
    pts = rejilla(0, 320, 7)
    esperado = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)
    assert np.abs(apply_homography(H, pts) - esperado).max() < 1e-9


def test_apply_homography_casos_compartidos_con_la_app():
    # Los mismos casos están en android/.../geom/HomographyTest.kt.
    H = np.array([[1.02, -0.05, 6.0], [0.05, 1.02, -4.0], [1e-4, -2e-4, 1.0]])
    obtenido = apply_homography(H, [(100, 50), (0, 0), (320, 240)])
    esperado = [(105.5, 52.0), (6.0, -4.0), (325.60975609756093, 260.9756097560976)]
    assert np.allclose(obtenido, esperado, atol=1e-9)


def test_apply_homography_identidad_no_mueve_nada():
    pts = rejilla()
    assert np.allclose(apply_homography(IDENTITY, pts), pts)


def test_ratio_test():
    distancias = np.array([[10, 40], [30, 35], [0, 0], [20, 26.5]])
    assert ratio_test(distancias, 0.75).tolist() == [True, False, False, False]


def test_box_mask_quita_las_cajas_ampliadas():
    mask = box_mask((100, 120), [(40, 30, 20, 20)], 0.5)     # ampliada: (30, 20, 40, 40)
    assert (mask[20:60, 30:70] == 0).all()
    assert mask[19, 50] == 255 and mask[60, 50] == 255 and mask[40, 29] == 255 and mask[40, 70] == 255
    assert (mask == 0).sum() == 40 * 40


def test_is_plausible():
    assert is_plausible(IDENTITY, 0.3, 0.002)
    assert is_plausible(movimiento(10, 1.1, 20, 10), 0.3, 0.002)
    assert not is_plausible(np.diag([-1.0, 1.0, 1.0]), 0.3, 0.002)        # espejo: det < 0
    assert not is_plausible(np.diag([2.0, 2.0, 1.0]), 0.3, 0.002)         # zoom ×2 de un fotograma a otro
    assert not is_plausible(movimiento(0, 1, 0, 0, p=(0.01, 0)), 0.3, 0.002)
    assert not is_plausible(None, 0.3, 0.002)


# --- Estimación del movimiento ---

@pytest.mark.parametrize("H_real", [
    movimiento(0, 1.0, 6, -4),                     # la cámara se desplaza
    movimiento(3, 1.02, 6, -4),                    # y además gira y se acerca un poco
    movimiento(-2, 0.98, -5, 3, p=(5e-5, -5e-5)),  # con algo de perspectiva
])
def test_recupera_una_homografia_conocida(H_real):
    antes = escena()
    despues = cv2.warpPerspective(antes, H_real, (320, 320))
    H, inliers = estimate_motion(antes, despues, [], [], **PARAMS)
    assert inliers >= config.MOTION_MIN_INLIERS
    error = np.abs(apply_homography(H, rejilla()) - apply_homography(H_real, rejilla())).max()
    assert error < 1.0, f"error {error:.2f} px"


def test_con_imagenes_que_no_tienen_nada_que_ver_devuelve_la_identidad():
    H, inliers = estimate_motion(escena(semilla=1), escena(semilla=2), [], [], **PARAMS)
    assert np.array_equal(H, IDENTITY)
    assert inliers < config.MOTION_MIN_INLIERS


def test_con_una_imagen_lisa_devuelve_la_identidad():
    liso = np.full((320, 320), 120, np.uint8)
    H, inliers = estimate_motion(liso, liso, [], [], **PARAMS)
    assert np.array_equal(H, IDENTITY) and inliers == 0


def test_la_persona_que_se_mueve_no_cuenta_si_se_excluye_su_caja():
    # La cámara se desplaza (6, −4), pero una "persona" (un trozo de textura de 60×60) se mueve además por su
    # cuenta (−25, +15). Con su caja excluida, la homografía es la del fondo.
    fondo = escena(semilla=3)
    persona = escena(60, 60, semilla=4)
    H_cam = movimiento(0, 1.0, 6, -4)
    antes = fondo.copy()
    antes[130:190, 130:190] = persona
    despues = cv2.warpPerspective(fondo, H_cam, (320, 320))
    despues[141:201, 111:171] = persona                            # (130, 130) + (6, −4) + (−25, +15) = (111, 141)
    caja_antes, caja_despues = (130, 130, 60, 60), (111, 141, 60, 60)

    H, _ = estimate_motion(antes, despues, [caja_antes], [caja_despues], **PARAMS)
    error = np.abs(apply_homography(H, rejilla(20, 300)) - apply_homography(H_cam, rejilla(20, 300))).max()
    assert error < 1.0, f"error {error:.2f} px"
