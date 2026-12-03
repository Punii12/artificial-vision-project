"""Dónde se buscan matrículas y qué se tapa a partir de los vehículos (anon/plate_search.py). Los mismos casos
están en android/.../detect/PlateSearchTest.kt."""

import pytest

from anon.plate_search import car_crop, combine, combine_single, crop_scale, crop_size, from_crop, small_vehicle_crops

COCHE = (100.0, 100.0, 300.0, 200.0)        # cercano: 300 px de ancho


def test_recorte_del_vehiculo_con_margen_y_dentro_de_la_imagen():
    assert car_crop(COCHE, 640, 480) == (70, 80, 430, 320)              # +10 % por lado
    assert car_crop((600.0, 400.0, 100.0, 100.0), 640, 480) == (590, 390, 640, 480)
    assert car_crop((700.0, 10.0, 50.0, 50.0), 640, 480) is None        # fuera de la imagen


def test_escala_del_recorte():
    assert crop_scale(200, 100) == pytest.approx(1.5)
    assert crop_scale(600, 300) == pytest.approx(384 / 600)               # sin pasar de 384
    assert crop_size((0, 0, 200, 100), 1.5) == (300, 150)
    assert crop_size((0, 0, 200, 10), 1.5) is None                        # < 16 px: no hay matrícula legible


def test_de_vuelta_al_fotograma():
    rect, size = (70, 80, 430, 320), (540, 360)                           # 360×240 ampliado ×1,5
    assert from_crop((150.0, 300.0, 60.0, 15.0), rect, size) == pytest.approx((170.0, 280.0, 40.0, 10.0))


def test_combinar_caso_compartido_con_la_app():
    coches = [(COCHE, 0.8), ((450.0, 300.0, 80.0, 60.0), 0.25)]          # uno cercano y otro lejano
    en_recortes = [((150.0, 250.0, 40.0, 10.0), 0.6),                    # dentro del cercano
                   ((10.0, 10.0, 40.0, 10.0), 0.9)]                      # fuera de todo vehículo: no vale
    imagen_entera = [((152.0, 251.0, 40.0, 10.0), 0.7),                  # la misma que la del recorte
                     ((560.0, 20.0, 50.0, 12.0), 0.55),                  # sin vehículo, pero muy segura
                     ((300.0, 20.0, 50.0, 12.0), 0.45)]                  # sin vehículo y poco segura: no vale
    placas = combine(coches, en_recortes, imagen_entera)
    assert [s for _, s in placas] == [pytest.approx(0.7), pytest.approx(0.55)]


def test_sin_matriculas_no_se_tapa_nada_del_vehiculo():
    # Ya no hay "zona probable": un vehículo sin matrícula encontrada no tapa nada.
    assert combine([(COCHE, 0.9)], [], []) == []


def test_una_sola_red_caso_compartido_con_la_app():
    # El mismo caso está en android/.../detect/PlateSearchTest.kt. Vehículos y matrículas de la misma pasada.
    coches = [(COCHE, 0.6)]
    placas = [((150.0, 250.0, 40.0, 10.0), 0.45),     # dentro del coche y ≥ 0,4: vale
              ((152.0, 251.0, 40.0, 10.0), 0.42),     # la misma, algo desplazada: se junta con la anterior
              ((10.0, 10.0, 40.0, 10.0), 0.45),       # fuera de todo vehículo y < 0,5: no vale
              ((560.0, 20.0, 50.0, 12.0), 0.55),      # fuera, pero ≥ 0,5: vale
              ((200.0, 200.0, 40.0, 10.0), 0.35)]     # dentro, pero < 0,4: no vale
    assert [s for _, s in combine_single(coches, placas)] == [pytest.approx(0.55), pytest.approx(0.45)]


def test_recortes_solo_de_vehiculos_estrechos_caso_compartido_con_la_app():
    # El mismo caso está en android/.../detect/PlateSearchTest.kt.
    coches = [((100.0, 100.0, 300.0, 200.0), 0.9),      # 300 px: no se recorta (ya se ve bastante grande)
              ((400.0, 200.0, 100.0, 60.0), 0.6)]       # 100 px: recorte con 20 % de margen, ampliado ×1,5
    assert small_vehicle_crops(coches, 640, 480) == [((380, 188, 520, 272), (210, 126))]


def test_una_red_con_recortes_y_la_caja_ampliada_caso_compartido_con_la_app():
    # El mismo caso está en android/.../detect/PlateSearchTest.kt.
    coches = [((400.0, 200.0, 100.0, 60.0), 0.6)]
    placas = [((395.0, 240.0, 20.0, 6.0), 0.42)]        # se sale 5 px por la izquierda: dentro con la caja ampliada
    recortes = [((430.0, 245.0, 24.0, 6.0), 0.47),      # de un recorte, ≥ 0,45: vale
                ((460.0, 210.0, 24.0, 6.0), 0.43)]      # de un recorte, < 0,45: no vale
    assert [s for _, s in combine_single(coches, placas, recortes)] == [pytest.approx(0.47), pytest.approx(0.42)]
    assert combine(coches, placas, [], 0.0) == []       # sin ampliar la caja, la primera no estaría dentro
