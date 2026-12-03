"""Candidatas a matrícula (anon/plates.py) y sus piezas, frente a OpenCV. Solo imágenes sintéticas: las
matrículas son datos personales y no van en los tests."""

import collections

import cv2
import numpy as np
import pytest

from anon.boxes import iou
from anon.components import connected_components, row_runs
from anon.filters import abs_to_uint8, sobel_x
from anon.morphology import close_rect, dilate_rect, erode_rect, open_rect
from anon.plates import plate_candidates
from anon.threshold import binarize, otsu_threshold


def imagen_aleatoria(h=60, w=80, semilla=0):
    return np.random.default_rng(semilla).integers(0, 256, (h, w), dtype=np.uint8)


def binaria_aleatoria(h=60, w=80, densidad=0.3, semilla=0):
    return np.where(np.random.default_rng(semilla).random((h, w)) < densidad, 255, 0).astype(np.uint8)


def coche_sintetico(placa=(250, 300, 150, 32), texto="1234 BCD", semilla=0):
    """Una "trasera de coche" de 640×480 en gris: degradado con ruido, un parachoques (borde horizontal), un
    borde vertical largo de la carrocería y una matrícula: rectángulo claro con la franja de la UE a la
    izquierda y el texto oscuro. Devuelve la imagen y la caja de la matrícula."""
    rng = np.random.default_rng(semilla)
    h, w = 480, 640
    img = np.tile(np.linspace(70, 150, w, dtype=np.float32), (h, 1)) + rng.normal(0, 3, (h, w)).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.line(img, (0, 380), (w - 1, 380), 40, 3)
    cv2.line(img, (120, 0), (120, h - 1), 30, 2)
    x, y, pw, ph = placa
    cv2.rectangle(img, (x, y), (x + pw - 1, y + ph - 1), 225, -1)
    banda = max(3, pw // 13)
    cv2.rectangle(img, (x, y), (x + banda - 1, y + ph - 1), 70, -1)
    grosor = max(1, ph // 16)
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 1.0, grosor)
    escala = min(0.72 * ph / th, 0.85 * (pw - banda) / tw)          # que el texto quepa en la matrícula
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
    cv2.putText(img, texto, (x + banda + (pw - banda - tw) // 2, y + (ph + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, escala, 25, grosor, cv2.LINE_AA)
    return img, placa


# --- Sobel ---

@pytest.mark.parametrize("tam", [(60, 80), (3, 3), (1, 7), (37, 2)])
def test_sobel_x_igual_que_cv2(tam):
    img = imagen_aleatoria(*tam)
    assert (sobel_x(img) == cv2.Sobel(img, cv2.CV_16S, 1, 0, ksize=3)).all()


def test_abs_to_uint8_igual_que_convertscaleabs():
    gx = cv2.Sobel(imagen_aleatoria(), cv2.CV_16S, 1, 0, ksize=3)
    assert (abs_to_uint8(gx) == cv2.convertScaleAbs(gx)).all()


def test_sobel_x_ve_bordes_verticales_y_no_horizontales():
    img = np.zeros((20, 20), np.uint8)
    img[:, 10:] = 200                        # borde vertical en x = 10
    img2 = np.zeros((20, 20), np.uint8)
    img2[10:, :] = 200                       # borde horizontal en y = 10
    assert np.abs(sobel_x(img)[5, 9:11]).min() == 800     # 4 × 200
    assert not sobel_x(img2).any()


# --- Otsu ---

@pytest.mark.parametrize("semilla", range(4))
def test_otsu_igual_que_cv2(semilla):
    img = imagen_aleatoria(semilla=semilla)
    t_cv, bin_cv = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    t = otsu_threshold(img)
    assert t == int(t_cv)
    assert (binarize(img, t) == bin_cv).all()


def test_otsu_separa_dos_poblaciones():
    rng = np.random.default_rng(5)
    oscuros = rng.normal(60, 8, 500).clip(0, 255).astype(np.uint8)
    claros = rng.normal(180, 8, 500).clip(0, 255).astype(np.uint8)
    img = np.concatenate([oscuros, claros]).reshape(20, 50)
    t = otsu_threshold(img)
    # Cualquier umbral del hueco entre las dos da la misma varianza entre clases; Otsu (como OpenCV) se queda
    # con el primero, justo al final de los oscuros. Lo que importa es que las separe del todo.
    assert oscuros.max() <= t < claros.min()
    assert t == int(cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0])


def test_otsu_imagen_lisa_igual_que_cv2():
    img = np.full((10, 10), 77, np.uint8)
    assert otsu_threshold(img) == int(cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0])


# --- Morfología ---

@pytest.mark.parametrize("kw,kh", [(17, 3), (5, 5), (1, 7), (3, 1)])
def test_morfologia_igual_que_cv2(kw, kh):
    img = binaria_aleatoria(densidad=0.2)
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    assert (dilate_rect(img, kw, kh) == cv2.dilate(img, se)).all()
    assert (erode_rect(img, kw, kh) == cv2.erode(img, se)).all()
    assert (close_rect(img, kw, kh) == cv2.morphologyEx(img, cv2.MORPH_CLOSE, se)).all()
    assert (open_rect(img, kw, kh) == cv2.morphologyEx(img, cv2.MORPH_OPEN, se)).all()


def test_morfologia_en_gris_igual_que_cv2():
    img = imagen_aleatoria()
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    assert (dilate_rect(img, 7, 3) == cv2.dilate(img, se)).all()
    assert (erode_rect(img, 7, 3) == cv2.erode(img, se)).all()


def test_el_cierre_junta_manchas_separadas_por_huecos_estrechos():
    img = np.zeros((9, 40), np.uint8)
    img[3:6, 5:10] = img[3:6, 16:21] = 255       # dos manchas a 6 px
    assert len(connected_components(img)) == 2
    assert len(connected_components(close_rect(img, 9, 3))) == 1


def test_elemento_estructurante_par_no_vale():
    with pytest.raises(ValueError):
        dilate_rect(binaria_aleatoria(), 4, 3)


# --- Componentes conexas ---

def test_row_runs():
    assert row_runs(np.array([0, 255, 255, 0, 255, 0, 0, 255])) == [(1, 3), (4, 5), (7, 8)]
    assert row_runs(np.zeros(5)) == []


def test_en_diagonal_es_la_misma_componente():
    img = np.zeros((4, 4), np.uint8)
    img[0, 0] = img[1, 1] = img[2, 2] = 255
    assert connected_components(img) == [(0, 0, 3, 3, 3)]


@pytest.mark.parametrize("densidad,semilla", [(0.1, 0), (0.3, 1), (0.5, 2), (0.7, 3)])
def test_componentes_iguales_que_cv2(densidad, semilla):
    img = binaria_aleatoria(80, 100, densidad, semilla)
    n, _, stats, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
    suyas = [tuple(int(v) for v in s) for s in stats[1:]]             # la 0 es el fondo
    assert collections.Counter(connected_components(img)) == collections.Counter(suyas)


# --- Candidatas ---

@pytest.mark.parametrize("placa", [(300, 200, 100, 22), (250, 300, 150, 32)])
def test_la_matricula_sale_como_candidata(placa):
    img, caja = coche_sintetico(placa)
    candidatas = plate_candidates(img).boxes
    assert max((iou(b, caja) for b in candidatas), default=0) > 0.8


def test_una_matricula_grande_sale_a_menor_escala():
    # A escala completa, la apertura rompe el puente fino que cruza el hueco entre "1234" y "BCD" y la mancha
    # se parte en dos mitades. Con la imagen a la mitad, la matrícula es mediana y sale entera. Por eso, con
    # los datos reales, buscar en varias escalas sube el recall (H5).
    img, caja = coche_sintetico((200, 250, 220, 48))
    assert max((iou(b, caja) for b in plate_candidates(img).boxes), default=0) < 0.5
    mitad = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
    caja_mitad = tuple(v / 2 for v in caja)
    # IoU ≥ 0,5, el mismo criterio de "encontrada" que lab/eval/plate_recall.py (la mancha cubre la altura de
    # los caracteres, no la de la matrícula entera).
    assert max((iou(b, caja_mitad) for b in plate_candidates(mitad).boxes), default=0) >= 0.5


def test_los_bordes_del_coche_no_salen_como_candidatas():
    # Sin matrícula: el parachoques (horizontal) no da bordes en x, y el borde vertical largo es estrecho y
    # alto, así que la proporción lo descarta.
    img, _ = coche_sintetico((0, 0, 0, 0))
    assert plate_candidates(img).boxes == []


def test_los_pasos_intermedios_cuadran():
    img, _ = coche_sintetico()
    s = plate_candidates(img)
    assert s.edges.dtype == np.uint8 and s.edges.shape == img.shape
    assert set(np.unique(s.binary)) <= {0, 255}
    assert ((s.binary == 255) == (s.edges > s.threshold)).all()
    assert (s.closed >= s.binary).all()                               # cerrar nunca quita blanco
    assert (s.opened <= s.closed).all()                               # abrir nunca añade blanco
