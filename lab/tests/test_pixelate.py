import cv2
import numpy as np
import pytest

from anon.boxes import block_counts
from anon.pixelate import block_edges, pixelate


def imagen_aleatoria(h=120, w=160, canales=3, semilla=0):
    rng = np.random.default_rng(semilla)
    forma = (h, w, canales) if canales > 1 else (h, w)
    return rng.integers(0, 256, size=forma, dtype=np.uint8)


def test_block_edges_reparte_los_pixeles():
    assert block_edges(10, 3).tolist() == [0, 3, 6, 10]
    assert block_edges(8, 8).tolist() == list(range(9))


@pytest.mark.parametrize("canales", [1, 3])
def test_cada_bloque_queda_de_un_solo_valor(canales):
    img = imagen_aleatoria(canales=canales)
    rect = (20, 10, 117, 91)                       # 97×81: no es múltiplo del número de bloques
    pixelate(img, rect, blocks=8, min_block=1)

    left, top, right, bottom = rect
    roi = img[top:bottom, left:right]
    nx, ny = block_counts(right - left, bottom - top, 8, 1)
    xs, ys = block_edges(right - left, nx), block_edges(bottom - top, ny)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        for x0, x1 in zip(xs[:-1], xs[1:]):
            bloque = roi[y0:y1, x0:x1].reshape(-1, canales)
            assert (bloque == bloque[0]).all()


def test_no_toca_nada_fuera_de_la_region():
    img = imagen_aleatoria()
    original = img.copy()
    pixelate(img, (20, 10, 117, 91))
    fuera = np.ones(img.shape[:2], dtype=bool)
    fuera[10:91, 20:117] = False
    assert (img[fuera] == original[fuera]).all()


def test_conserva_la_media_de_la_region():
    img = imagen_aleatoria()
    original = img.copy()
    pixelate(img, (20, 10, 117, 91))
    antes = original[10:91, 20:117].astype(float).mean()
    despues = img[10:91, 20:117].astype(float).mean()
    assert abs(antes - despues) <= 0.5          # solo difiere por el redondeo de cada bloque


def test_coincide_con_los_dos_resize_de_la_app():
    # Con un tamaño múltiplo del número de bloques, INTER_AREA da exactamente la media de cada bloque.
    img = imagen_aleatoria()
    rect = (16, 8, 80, 56)                          # 64×48 → 8×6 bloques de 8×8
    roi = img[8:56, 16:80].copy()
    nx, ny = block_counts(64, 48, 8, 8)
    assert (nx, ny) == (8, 6)
    pequena = cv2.resize(roi, (nx, ny), interpolation=cv2.INTER_AREA)
    esperado = cv2.resize(pequena, (64, 48), interpolation=cv2.INTER_NEAREST)

    pixelate(img, rect, blocks=8, min_block=8)
    diferencia = np.abs(img[8:56, 16:80].astype(int) - esperado.astype(int))
    assert diferencia.max() <= 1                    # ±1 por el redondeo


def test_una_region_pequena_se_pixela_con_bloques_del_tamano_minimo():
    # Cara lejana: 32×32 px. Con 8 bloques por lado serían de 4 px; con el mínimo de 8 px, quedan 4×4 bloques.
    img = imagen_aleatoria()
    pixelate(img, (40, 40, 72, 72), blocks=8, min_block=8)
    roi = img[40:72, 40:72]
    for y in range(0, 32, 8):
        for x in range(0, 32, 8):
            bloque = roi[y:y + 8, x:x + 8].reshape(-1, 3)
            assert (bloque == bloque[0]).all()
    assert len({tuple(p) for p in roi[::8, ::8].reshape(-1, 3)}) > 1   # pero no toda la región igual


def test_region_de_un_pixel():
    img = imagen_aleatoria()
    original = img.copy()
    pixelate(img, (5, 5, 6, 6))
    assert (img == original).all()                  # la media de un píxel es él mismo
