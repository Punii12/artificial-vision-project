"""NCC en NumPy (anon/ncc.py) frente a cv2.matchTemplate(TM_CCOEFF_NORMED). Solo imágenes sintéticas."""

import cv2
import numpy as np
import pytest

from anon.ncc import best_match, ncc_map


def textura(h=120, w=160, semilla=0, sigma=2.0):
    """Ruido suavizado: tiene estructura a varias escalas, como una imagen natural."""
    rng = np.random.default_rng(semilla)
    ruido = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    return cv2.normalize(ruido, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


@pytest.mark.parametrize("tam", [(8, 8), (21, 15), (40, 32)])
def test_igual_que_cv2_matchtemplate(tam):
    img = textura()
    h, w = tam
    plantilla = textura(h, w, semilla=1)
    esperado = cv2.matchTemplate(img, plantilla, cv2.TM_CCOEFF_NORMED)
    obtenido = ncc_map(img, plantilla)
    assert obtenido.shape == esperado.shape
    assert np.abs(obtenido - esperado).max() < 1e-4


def test_encuentra_un_trozo_de_la_propia_imagen():
    img = textura()
    x0, y0, w, h = 57, 33, 30, 24
    x, y, score = best_match(img, img[y0:y0 + h, x0:x0 + w])
    assert (x, y) == (x0, y0)
    assert score == pytest.approx(1.0, abs=1e-5)


def test_no_cambia_si_la_imagen_se_aclara_o_se_oscurece():
    img = textura()
    plantilla = img[40:70, 60:90]
    # I → 0,6·I + 50: otro brillo y otro contraste (sin saturar a 0 ni a 255).
    otra_luz = np.clip(img.astype(np.float64) * 0.6 + 50, 0, 255).round().astype(np.uint8)
    original = ncc_map(img, plantilla)
    cambiada = ncc_map(otra_luz, plantilla)
    assert np.abs(original - cambiada).max() < 0.02          # solo el redondeo a enteros
    assert best_match(otra_luz, plantilla)[:2] == (60, 40)


def test_sigue_a_la_plantilla_cuando_la_imagen_se_mueve():
    # La "cara" (un trozo de textura) se desplaza 7 px a la derecha y 3 abajo entre dos fotogramas.
    escena = textura(200, 240, semilla=4)
    antes = escena[50:170, 40:200]
    despues = escena[47:167, 33:193]                         # = antes desplazado (+7, +3)
    plantilla = antes[40:70, 60:90]
    x, y, score = best_match(despues, plantilla)
    assert (x, y) == (67, 43)
    assert score > 0.99


def test_ventana_lisa_da_cero_como_opencv():
    img = textura()
    img[20:60, 20:80] = 128                                  # un trozo liso: la NCC no está definida
    plantilla = textura(16, 16, semilla=2)
    esperado = cv2.matchTemplate(img, plantilla, cv2.TM_CCOEFF_NORMED)
    obtenido = ncc_map(img, plantilla)
    assert obtenido[25, 25] == 0.0                           # ventana entera dentro del trozo liso
    assert np.abs(obtenido - esperado).max() < 1e-4


def test_plantilla_lisa_da_uno_en_todas_partes_como_opencv():
    # No está definida, y OpenCV devuelve 1 en todas partes: una plantilla lisa "encaja" en cualquier sitio.
    # Por eso la app no guarda plantillas lisas.
    img = textura()
    plantilla = np.full((10, 10), 90, np.uint8)
    assert (ncc_map(img, plantilla) == 1).all()
    assert (cv2.matchTemplate(img, plantilla, cv2.TM_CCOEFF_NORMED) == 1).all()
