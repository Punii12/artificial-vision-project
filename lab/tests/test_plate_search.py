"""Dónde se buscan matrículas y qué se tapa a partir de los vehículos (anon/plate_search.py). Los mismos casos
están en android/.../detect/PlateSearchTest.kt."""

import pytest

from anon import config
from anon.plate_search import car_crop, combine, crop_scale, crop_size, from_crop, plate_zone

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


def test_zona_probable():
    assert plate_zone(COCHE) == pytest.approx((115.0, 170.0, 270.0, 124.0))


def test_combinar_caso_compartido_con_la_app():
    coches = [(COCHE, 0.8), ((450.0, 300.0, 80.0, 60.0), 0.25)]          # uno cercano y otro lejano
    en_recortes = [((150.0, 250.0, 40.0, 10.0), 0.6),                    # dentro del cercano
                   ((10.0, 10.0, 40.0, 10.0), 0.9)]                      # fuera de todo vehículo: no vale
    imagen_entera = [((152.0, 251.0, 40.0, 10.0), 0.7),                  # la misma que la del recorte
                     ((560.0, 20.0, 50.0, 12.0), 0.55),                  # sin vehículo, pero muy segura
                     ((300.0, 20.0, 50.0, 12.0), 0.45)]                  # sin vehículo y poco segura: no vale
    placas, zonas = combine(coches, en_recortes, imagen_entera)
    assert [s for _, s in placas] == [pytest.approx(0.7), pytest.approx(0.55)]
    assert zonas == []                                                   # el cercano ya tiene matrícula
    # Sin la matrícula del cercano, se tapa su zona; el lejano (80 px, 0,25) no lleva zona.
    placas, zonas = combine(coches, [], [((560.0, 20.0, 50.0, 12.0), 0.55)])
    assert zonas == [pytest.approx(plate_zone(COCHE))]


def test_la_zona_solo_en_vehiculos_seguros_y_cercanos():
    cercano_dudoso = [(COCHE, config.CAR_ZONE_THRESHOLD - 0.01)]
    lejano_seguro = [((0.0, 0.0, config.CAR_ZONE_MIN_WIDTH - 1.0, 100.0), 0.9)]
    assert combine(cercano_dudoso, [], [])[1] == []
    assert combine(lejano_seguro, [], [])[1] == []
