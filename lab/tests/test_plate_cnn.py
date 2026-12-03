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
def test_matriculas_a_paso_8_y_vehiculos_a_paso_16(red, alto, ancho):
    with torch.no_grad():
        heat, size, offset, car_heat, car_size, car_offset = red(torch.rand(1, 3, alto, ancho) * 255)
    assert heat.shape == (1, 1, alto // 8, ancho // 8)
    assert size.shape == offset.shape == (1, 2, alto // 8, ancho // 8)
    assert car_heat.shape == (1, 1, alto // 16, ancho // 16)
    assert car_size.shape == car_offset.shape == (1, 2, alto // 16, ancho // 16)
    for h in (heat, car_heat):
        assert 0 <= float(h.min()) and float(h.max()) <= 1


def test_sin_vehiculos_es_la_red_v2():
    with torch.no_grad():
        salidas = PlateNet(pretrained=False, vehicles=False)(torch.rand(1, 3, 288, 384) * 255)
    assert len(salidas) == 3


def test_al_empezar_los_heatmaps_estan_casi_todo_bajos(red):
    with torch.no_grad():
        heat, _, _, car_heat, _, _ = red(torch.rand(1, 3, 288, 384) * 255)
    assert float(heat.mean()) < 0.2 and float(car_heat.mean()) < 0.2     # sesgo −2,19 → sigmoide ≈ 0,1


def test_las_matriculas_sin_anotar_no_cuentan():
    # Una foto de COCO con coches: sus matrículas no están anotadas, así que un pico de matrícula no se castiga.
    heat_t = torch.zeros(1, 36, 48)
    mask = torch.zeros(1, 36, 48, dtype=torch.bool)
    pico = torch.zeros(1, 36, 48)
    pico[0, 10, 10] = 0.9
    assert float(focal_loss(pico, heat_t, mask, valid=torch.tensor([False]))) == 0.0
    assert float(focal_loss(pico, heat_t, mask, valid=torch.tensor([True]))) > 1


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
    img, heat, size, offset, mask, negative, valid, *_ = sample(path, [box], [], 1.0, False, np.random.default_rng(0))
    assert img.shape == (3, config.PLATE_CNN_CROP_H, config.PLATE_CNN_CROP_W)
    assert not negative and valid
    assert mask.sum() == 1 and mask[19, 27]
    assert heat[19, 27] == pytest.approx(1.0)
    assert np.exp(size[:, 19, 27]) == pytest.approx((80 / 8, 20 / 8))


@pytest.mark.parametrize("train", [False, True])
def test_un_negativo_no_tiene_centros(foto, train):
    path, _ = foto
    img, heat, size, offset, mask, negative, valid, car_heat, _, _, car_mask = sample(path, [], [], 1.0, train,
                                                                                      np.random.default_rng(0))
    assert negative and valid
    assert not heat.any() and not mask.any() and not car_heat.any() and not car_mask.any()
    assert img.shape == (3, config.PLATE_CNN_CROP_H, config.PLATE_CNN_CROP_W)


def test_pick_negatives_sin_repetir_y_segun_el_peso():
    pool = [(f"ligero{i}", [], 1.0) for i in range(50)] + [(f"pesado{i}", [], 1000.0) for i in range(5)]
    picked = pick_negatives(pool, 5, np.random.default_rng(0))
    assert len({p[0] for p in picked}) == 5
    assert sum(p[0].startswith("pesado") for p in picked) >= 4
    assert len(pick_negatives(pool[:3], 10, np.random.default_rng(0))) == 3     # no más de los que hay
    assert pick_negatives([], 5, np.random.default_rng(0)) == []


def test_vehiculo_en_la_rejilla_de_paso_16_y_recortado_al_recorte(foto):
    # Un coche de (500, 300)–(900, 700) en la foto de 1280 → (250, 150)–(450, 350) a 640 → en el recorte central
    # (x0 = 128, y0 = 96): (122, 54)–(322, 254), centro (222, 154) → celda (13, 9) de la rejilla de paso 16.
    path, _ = foto
    *_, car_heat, car_size, _, car_mask = sample(path, [], [(500.0, 300.0, 400.0, 400.0)], 1.0, False,
                                                 np.random.default_rng(0))
    assert car_mask.sum() == 1 and car_mask[9, 13]
    assert np.exp(car_size[:, 9, 13]) == pytest.approx((200 / 16, 200 / 16))
    # Uno que se sale casi entero del recorte no cuenta.
    *_, car_mask = sample(path, [], [(0.0, 0.0, 300.0, 200.0)], 1.0, False, np.random.default_rng(0))
    assert not car_mask.any()


def test_foto_con_vehiculos_y_matriculas_sin_anotar(foto):
    path, _ = foto
    _, heat, _, _, mask, negative, valid, *_ = sample(path, None, [(500.0, 300.0, 400.0, 400.0)], 1.0, False,
                                                      np.random.default_rng(0))
    assert not valid and not negative and not mask.any()
