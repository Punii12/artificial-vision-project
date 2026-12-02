"""Viola-Jones en NumPy (anon/haar.py) frente a cv2.CascadeClassifier.

Con imágenes sintéticas, la cascada entera no encuentra nada y compararla no demostraría mucho. Por eso se
recorta la cascada a sus primeras etapas: muchas ventanas de una textura las pasan, y hay cientos de
detecciones que tienen que coincidir una a una (posición, tamaño y suma de la última etapa).
"""

import collections
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from anon import config, haar


def textura(h=150, w=200, semilla=1):
    """Ruido suavizado: tiene bordes y manchas a varias escalas, como una imagen natural."""
    rng = np.random.default_rng(semilla)
    ruido = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3)
    return cv2.normalize(ruido, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def cascada_recortada(origen, etapas, carpeta):
    """Copia del XML de OpenCV con solo sus primeras `etapas` etapas."""
    arbol = ET.parse(origen)
    cascada = arbol.getroot().find("cascade")
    lista = cascada.find("stages")
    for etapa in list(lista)[etapas:]:
        lista.remove(etapa)
    cascada.find("stageNum").text = str(etapas)
    ruta = carpeta / f"recortada_{etapas}.xml"
    arbol.write(ruta, xml_declaration=True, encoding="utf-8")   # OpenCV necesita la cabecera <?xml?>
    return ruta


def como_tuplas(rects):
    return [tuple(int(v) for v in r) for r in rects]


# --- Imagen integral ---

def test_integral_igual_que_cv2():
    img = np.random.default_rng(0).integers(0, 256, (60, 80), dtype=np.uint8)
    ii, sq = haar.integral_images(img)
    suma, cuadrados = cv2.integral2(img)
    assert (ii == suma).all()
    assert (sq == cuadrados).all()


def test_rect_sum_igual_que_sumar_los_pixeles():
    img = np.random.default_rng(1).integers(0, 256, (60, 80), dtype=np.uint8)
    ii, _ = haar.integral_images(img)
    for x, y, w, h in [(0, 0, 80, 60), (5, 7, 1, 1), (10, 20, 30, 15), (79, 59, 1, 1)]:
        assert haar.rect_sum(ii, x, y, w, h) == img[y:y + h, x:x + w].astype(np.int64).sum()


def test_rect_sum_con_arrays_de_ventanas():
    img = np.random.default_rng(2).integers(0, 256, (40, 40), dtype=np.uint8)
    ii, _ = haar.integral_images(img)
    xs, ys = np.array([0, 3, 10]), np.array([0, 5, 20])
    esperado = [img[y:y + 8, x:x + 6].sum() for x, y in zip(xs, ys)]
    assert list(haar.rect_sum(ii, xs, ys, 6, 8)) == esperado


# --- Lectura del XML ---

def test_load_cascade_frontal_y_perfil():
    frontal = haar.load_cascade(config.HAAR_FRONTAL)
    assert (frontal.win_w, frontal.win_h) == (24, 24)
    assert len(frontal.stage_sizes) == 25
    assert sum(frontal.stage_sizes) == len(frontal.feature_idx) == 2913
    perfil = haar.load_cascade(config.HAAR_PROFILE)
    assert (perfil.win_w, perfil.win_h) == (20, 20)
    assert len(perfil.stage_sizes) == 26


def test_load_cascade_rechaza_las_de_arboles(tmp_path):
    # haarcascade_frontalface_alt2 usa árboles de 2 nodos, no tocones: no está soportada.
    alt2 = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
    with pytest.raises(ValueError, match="tocones"):
        haar.load_cascade(alt2)


# --- Detección: igual que OpenCV ---

@pytest.mark.parametrize("etapas", [5, 8, 12])
def test_cascada_recortada_da_las_mismas_ventanas_que_opencv(etapas, tmp_path):
    ruta = cascada_recortada(config.HAAR_FRONTAL, etapas, tmp_path)
    img = textura()
    h, w = img.shape
    nuestras, sumas = haar.detect_raw(img, haar.load_cascade(ruta), 1.1)

    opencv = cv2.CascadeClassifier(str(ruta))
    suyas, _, pesos = opencv.detectMultiScale3(img, scaleFactor=1.1, minNeighbors=0, outputRejectLevels=True)
    suyas = como_tuplas(suyas)

    # Sin agrupar (OpenCV recorta al borde al final): las mismas ventanas, ni una más ni una menos.
    recortadas = haar.clip_rects(nuestras, w, h)
    assert len(suyas) > 100, "la prueba no sirve si casi no hay ventanas que comparar"
    assert collections.Counter(recortadas) == collections.Counter(suyas)
    # Y con la misma suma en la última etapa (las ventanas que se salen del borde cambian al recortarlas).
    nuestras_sumas = {r: s for r, s in zip(nuestras, sumas) if haar.clip_rects([r], w, h) == [r]}
    for r, peso in zip(suyas, np.ravel(pesos)):
        if r in nuestras_sumas:
            assert nuestras_sumas[r] == pytest.approx(peso, abs=1e-9)

    # Agrupadas (minNeighbors = 3), como las devuelve detectMultiScale.
    agrupadas = haar.detect(img, haar.load_cascade(ruta), 1.1, 3)
    assert sorted(agrupadas) == sorted(como_tuplas(opencv.detectMultiScale(img, scaleFactor=1.1, minNeighbors=3)))


@pytest.mark.parametrize("xml", [config.HAAR_FRONTAL, config.HAAR_PROFILE])
def test_cascada_entera_igual_que_opencv_en_una_imagen_sin_caras(xml):
    img = textura(semilla=3)
    nuestras = haar.detect(img, haar.load_cascade(xml), config.HAAR_SCALE_FACTOR, config.HAAR_MIN_NEIGHBORS)
    suyas = cv2.CascadeClassifier(str(xml)).detectMultiScale(
        img, scaleFactor=config.HAAR_SCALE_FACTOR, minNeighbors=config.HAAR_MIN_NEIGHBORS)
    assert sorted(nuestras) == sorted(como_tuplas(suyas))


def test_ventanas_lisas_no_se_evaluan():
    # Una imagen lisa: σ = 0 en todas las ventanas, así que ninguna llega a la cascada.
    img = np.full((60, 60), 128, np.uint8)
    rects, _ = haar.detect_raw(img, haar.load_cascade(config.HAAR_FRONTAL), 1.1)
    assert rects == []


def test_pyramid_scales_para_cuando_la_imagen_es_como_la_ventana():
    cascada = haar.load_cascade(config.HAAR_FRONTAL)
    escalas = haar.pyramid_scales(100, 50, cascada, 1.1)
    assert escalas[0] == 1.0
    assert all(b == pytest.approx(a * 1.1, rel=1e-6) for a, b in zip(escalas, escalas[1:]))
    assert round(50 / float(escalas[-1])) > 24            # la última aún deja sitio a la ventana
    assert round(50 / (float(escalas[-1]) * 1.1)) <= 24   # la siguiente ya no


# --- Agrupar ---

def test_group_rectangles_igual_que_cv2():
    rng = np.random.default_rng(4)
    centros = rng.uniform(30, 300, (6, 2))
    rects = []
    for cx, cy in centros:
        lado = rng.uniform(25, 80)
        for _ in range(int(rng.integers(1, 7))):    # grupos de 1 a 6 detecciones casi iguales
            dx, dy, dl = rng.normal(0, 0.05 * lado, 3)
            rects.append((int(cx + dx), int(cy + dy), int(lado + dl), int(lado + dl)))
    for umbral in range(0, 5):
        nuestras, votos = haar.group_rectangles(rects, umbral)
        suyas, sus_votos = cv2.groupRectangles(rects, umbral, haar.GROUP_EPS)
        assert nuestras == como_tuplas(suyas)
        if umbral > 0:
            assert votos == list(np.ravel(sus_votos))


# --- Con caras reales (opcional: data/caras/, fuera de git) ---

@pytest.mark.data
def test_caras_reales_igual_que_opencv():
    carpeta = config.DATA_DIR / "caras"
    imagenes = sorted(p for p in carpeta.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not imagenes:
        pytest.skip("no hay imágenes en data/caras/")
    frontal = haar.load_cascade(config.HAAR_FRONTAL)
    opencv = cv2.CascadeClassifier(str(config.HAAR_FRONTAL))
    for ruta in imagenes:
        gris = cv2.cvtColor(cv2.imread(str(ruta)), cv2.COLOR_BGR2GRAY)
        nuestras = haar.detect(gris, frontal, config.HAAR_SCALE_FACTOR, config.HAAR_MIN_NEIGHBORS)
        suyas = opencv.detectMultiScale(gris, scaleFactor=config.HAAR_SCALE_FACTOR,
                                        minNeighbors=config.HAAR_MIN_NEIGHBORS)
        assert sorted(nuestras) == sorted(como_tuplas(suyas)), ruta.name
