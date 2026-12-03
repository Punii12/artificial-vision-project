"""HOG en NumPy (anon/hog.py) frente a cv2.HOGDescriptor. Solo imágenes sintéticas."""

import cv2
import numpy as np
import pytest

from anon.hog import FACE, PLATE, HogParams, hog

# La diferencia que queda viene de la orientación: OpenCV usa un atan2 aproximado (cv2.cartToPolar) y aquí
# np.arctan2 exacto. Medido: máx. ~3e-4 con recortes reales de matrícula.
TOL = 1e-3


def ventanas(p: HogParams, n=20, semilla=0, suave=False):
    rng = np.random.default_rng(semilla)
    w = rng.integers(0, 256, (n, p.win[1], p.win[0]), dtype=np.uint8)
    if suave:   # con estructura, más parecido a una imagen real que el ruido puro
        w = np.stack([cv2.GaussianBlur(v, (0, 0), 2) for v in w])
    return w


def opencv(p: HogParams, wins):
    d = cv2.HOGDescriptor(*p.cv2_args())
    return np.stack([d.compute(w).ravel() for w in wins])


@pytest.mark.parametrize("p", [PLATE, FACE], ids=["matricula_112x24", "cara_64x64"])
@pytest.mark.parametrize("suave", [False, True])
def test_igual_que_cv2_hogdescriptor(p, suave):
    wins = ventanas(p, suave=suave)
    ours, ref = hog(wins, p), opencv(p, wins)
    assert ours.shape == ref.shape == (len(wins), p.size)
    assert np.abs(ours - ref).max() < TOL


def test_tamano_del_descriptor():
    assert PLATE.blocks == (13, 2) and PLATE.size == 13 * 2 * 4 * 9 == 936
    assert FACE.size == 7 * 7 * 4 * 9 == 1764


def test_una_sola_ventana():
    w = ventanas(PLATE, n=1)[0]
    assert hog(w).shape == (936,)
    assert np.allclose(hog(w), hog(w[None])[0])


def test_ventana_lisa_da_ceros():
    assert not hog(np.full((24, 112), 128, np.uint8)).any()


def test_un_borde_vertical_vota_a_los_bins_de_0_y_180_grados():
    # Gradiente horizontal (orientación 0°): está justo entre el bin de 10° (0) y el de 170° (8).
    w = np.zeros((24, 112), np.uint8)
    w[:, 56:] = 200
    d = hog(w).reshape(-1, 9)
    energia_por_bin = d.sum(axis=0)
    assert set(np.argsort(energia_por_bin)[-2:]) == {0, 8}
    assert np.abs(hog(w) - opencv(PLATE, [w])[0]).max() < TOL


def test_el_orden_de_los_bloques_es_por_columnas_como_opencv():
    # Un borde en x = 4: solo lo ve la primera columna de bloques (x de 0 a 15; la segunda empieza en x = 8).
    # Por columnas, son los bloques 0 y 1 (de arriba abajo); por filas serían el 0 y el 13.
    w = np.zeros((24, 112), np.uint8)
    w[:, 4:] = 200
    d = hog(w).reshape(PLATE.blocks[0] * PLATE.blocks[1], -1)
    con_energia = np.flatnonzero(d.sum(axis=1) > 0)
    assert list(con_energia) == [0, 1]
    assert np.abs(hog(w) - opencv(PLATE, [w])[0]).max() < TOL


def test_ventana_de_otro_tamano_falla():
    with pytest.raises(ValueError):
        hog(np.zeros((24, 100), np.uint8))
