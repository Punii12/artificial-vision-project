"""La CNN de matrículas (lab/train/plate_cnn.py) y su exportación a ONNX, con una red sin entrenar (no necesita
datos ni descargar pesos): formas de la salida, que valga en vertical y en apaisado, y que OpenCV DNN (lo que
usa la app) dé lo mismo que PyTorch."""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "export"))

import cv2  # noqa: E402
from export_plate_cnn import check, export  # noqa: E402
from plate_cnn import PlateNet, focal_loss, loss_fn, pick_negatives, sample  # noqa: E402

from anon import config  # noqa: E402
from anon.centernet import make_targets  # noqa: E402


@pytest.fixture(scope="module")
def red():
    torch.manual_seed(0)
    return PlateNet(pretrained=False).eval()


@pytest.mark.parametrize("alto,ancho", [(288, 384), (480, 640), (640, 480)])
def test_salidas_en_rejilla_de_paso_8(red, alto, ancho):
    with torch.no_grad():
        heat, size, offset = red(torch.rand(1, 3, alto, ancho) * 255)
    assert heat.shape == (1, 1, alto // 8, ancho // 8)
    assert size.shape == offset.shape == (1, 2, alto // 8, ancho // 8)
    assert 0 <= float(heat.min()) and float(heat.max()) <= 1


def test_al_empezar_el_heatmap_esta_casi_todo_bajo(red):
    with torch.no_grad():
        heat, _, _ = red(torch.rand(1, 3, 288, 384) * 255)
    assert float(heat.mean()) < 0.2       # sesgo inicial −2,19 → sigmoide ≈ 0,1


def test_perdida_casi_cero_si_la_prediccion_es_perfecta():
    # No es 0 exacto: en la focal de CenterNet, los vecinos del centro (que valen < 1 por la gaussiana) aportan
    # un poco aunque la red acierte su valor.
    heat, size, offset, mask = make_targets([(100, 60, 80, 20)], 48, 36, 8)
    t = [torch.from_numpy(a)[None] for a in (heat, size, offset, mask)]
    perfect = (torch.from_numpy(heat)[None, None], t[1], t[2])
    assert float(loss_fn(perfect, *t)) < 0.05
    # Y si se equivoca en el centro, la focal lo castiga.
    mal = torch.zeros_like(perfect[0]) + 0.01
    assert float(focal_loss(mal[:, 0], t[0], t[3])) > 1


def test_onnx_con_opencv_da_lo_mismo_que_pytorch(red, tmp_path):
    path = tmp_path / "red.onnx"
    export(red, path)
    assert check(red, path) < 1e-4


@pytest.fixture
def foto(tmp_path):
    """Foto de 1280×960 (como las de UC3M-LP) con una "matrícula" blanca de 160×40 centrada en (700, 500)."""
    img = np.full((960, 1280, 3), 90, np.uint8)
    img[480:520, 620:780] = 255
    path = tmp_path / "foto.jpg"
    cv2.imwrite(str(path), img)
    return path, (620, 480, 160, 40)


def test_al_validar_la_foto_se_ve_como_en_la_app(foto):
    # Zoom 1 = lado largo a 640 px (escala 0,5) y recorte central de 384×288: x0 = 128, y0 = 96. El centro de
    # la matrícula, (700, 500) → (350, 250) → (222, 154) en el recorte → celda (27, 19) de la rejilla de paso 8.
    path, box = foto
    img, heat, size, offset, mask, negative = sample(path, [box], 1.0, False, np.random.default_rng(0))
    assert img.shape == (3, config.PLATE_CNN_CROP_H, config.PLATE_CNN_CROP_W)
    assert not negative
    assert mask.sum() == 1 and mask[19, 27]
    assert heat[19, 27] == pytest.approx(1.0)
    assert np.exp(size[:, 19, 27]) == pytest.approx((80 / 8, 20 / 8))


@pytest.mark.parametrize("train", [False, True])
def test_un_negativo_no_tiene_centros(foto, train):
    path, _ = foto
    img, heat, size, offset, mask, negative = sample(path, [], 1.0, train, np.random.default_rng(0))
    assert negative
    assert not heat.any() and not mask.any()
    assert img.shape == (3, config.PLATE_CNN_CROP_H, config.PLATE_CNN_CROP_W)


def test_pick_negatives_sin_repetir_y_segun_el_peso():
    pool = [(f"ligero{i}", [], 1.0) for i in range(50)] + [(f"pesado{i}", [], 1000.0) for i in range(5)]
    picked = pick_negatives(pool, 5, np.random.default_rng(0))
    assert len({p[0] for p in picked}) == 5
    assert sum(p[0].startswith("pesado") for p in picked) >= 4
    assert len(pick_negatives(pool[:3], 10, np.random.default_rng(0))) == 3     # no más de los que hay
    assert pick_negatives([], 5, np.random.default_rng(0)) == []
