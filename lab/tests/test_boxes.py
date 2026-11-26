"""Mismos casos que android/app/src/test/.../geom/GeometryTest.kt: las dos implementaciones deben coincidir."""

import pytest

from anon.boxes import block_counts, detection_size, expand_box, iou, pixel_rect, round_half_up, scale_box


def test_round_half_up_como_kotlin():
    assert round_half_up(2.5) == 3      # round(2.5) de Python daría 2
    assert round_half_up(3.5) == 4
    assert round_half_up(2.49) == 2


def test_detection_size_reduce_el_lado_largo_y_conserva_la_proporcion():
    assert detection_size(480, 640, 320) == (240, 320)
    assert detection_size(640, 480, 320) == (320, 240)
    assert detection_size(1280, 720, 320) == (320, 180)


def test_detection_size_nunca_amplia():
    assert detection_size(480, 640, 1000) == (480, 640)


def test_scale_box():
    assert scale_box((10, 20, 30, 40), 2, 2) == (20, 40, 60, 80)


def test_expand_box_amplia_cada_lado_una_fraccion_del_tamano():
    assert expand_box((100, 100, 100, 200), 0.25) == (75, 50, 150, 300)


def test_iou_de_cajas_iguales_disjuntas_que_se_tocan_solapadas_y_contenidas():
    a = (0, 0, 10, 10)
    assert iou(a, a) == pytest.approx(1)
    assert iou(a, (20, 0, 10, 10)) == 0
    assert iou(a, (10, 0, 10, 10)) == 0                      # solo comparten un borde
    assert iou(a, (5, 0, 10, 10)) == pytest.approx(1 / 3)    # 50 / (100 + 100 − 50)
    assert iou(a, (0, 0, 5, 5)) == pytest.approx(0.25)       # 25 / 100
    assert iou(a, (5, 3, 10, 10)) == pytest.approx(iou((5, 3, 10, 10), a))  # simétrico


def test_pixel_rect_redondea_hacia_fuera():
    assert pixel_rect((10.6, 20.2, 20.1, 20.1), 640, 480) == (10, 20, 31, 41)


def test_pixel_rect_recorta_a_la_imagen():
    assert pixel_rect((-10, -5, 40, 45), 640, 480) == (0, 0, 30, 40)
    assert pixel_rect((600, 440, 100, 100), 640, 480) == (600, 440, 640, 480)


@pytest.mark.parametrize("box", [(700, 10, 50, 50), (-60, 10, 50, 50)])
def test_pixel_rect_none_si_la_caja_queda_fuera(box):
    assert pixel_rect(box, 640, 480) is None


def test_block_counts_bloques_cuadrados_con_n_en_el_lado_largo():
    assert block_counts(100, 100, 8, 1) == (8, 8)
    assert block_counts(50, 100, 8, 1) == (4, 8)
    assert block_counts(160, 100, 8, 1) == (8, 5)


def test_block_counts_nunca_mas_bloques_que_pixeles():
    assert block_counts(3, 2, 8, 1) == (3, 2)
    assert block_counts(1, 1, 8, 1) == (1, 1)


def test_block_counts_con_bloque_minimo_las_regiones_pequenas_tienen_menos_bloques():
    assert block_counts(200, 100, 8, 8) == (8, 4)     # bloques de 25 px ≥ 8: el mínimo no cambia nada
    assert block_counts(32, 32, 8, 8) == (4, 4)       # saldrían de 4 px → bloques de 8
    assert block_counts(40, 20, 8, 8) == (5, 3)       # 20 / 8 = 2,5 → 3 (los empates suben, como en Kotlin)
    assert block_counts(12, 12, 8, 8) == (2, 2)
    assert block_counts(4, 4, 8, 8) == (1, 1)         # más pequeña que un bloque: un solo color
