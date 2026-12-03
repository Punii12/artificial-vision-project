"""Selección de los negativos de COCO para la CNN de matrículas (lab/train/prepare_coco_negatives.py), con un
COCO de mentira: no necesita los zips."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from prepare_coco_negatives import select_negatives  # noqa: E402


def coco_de_prueba(n_extra: int = 0) -> dict:
    categories = [{"id": i, "name": n} for i, n in
                  enumerate(["person", "car", "keyboard", "stop sign", "truck", "dog", "tv"], 1)]
    cats_by_image = {1: ["person"], 2: ["car", "person"], 3: ["keyboard"], 4: ["stop sign"], 5: ["truck"],
                     6: [], 7: ["dog", "tv"]}
    for i in range(n_extra):
        cats_by_image[100 + i] = ["dog"]
    ids = {c["name"]: c["id"] for c in categories}
    images = [{"id": i, "file_name": f"{i:012d}.jpg", "width": 640, "height": 480} for i in cats_by_image]
    annotations = [{"image_id": i, "category_id": ids[c]} for i, cs in cats_by_image.items() for c in cs]
    return {"categories": categories, "images": images, "annotations": annotations}


def test_fuera_los_vehiculos_y_las_calles():
    selected = select_negatives(coco_de_prueba(), test_fraction=0.0)
    kept = {int(k.split("/")[1]) for k in selected}
    assert kept == {1, 3, 6, 7}           # sin coche (2), señal de stop (4) ni camión (5); sin anotar (6) vale
    assert all(k.startswith("train/") for k in selected)


def test_marca_las_fotos_con_texto_probable():
    selected = select_negatives(coco_de_prueba(), test_fraction=0.0)
    texto = {int(k.split("/")[1]) for k, v in selected.items() if v["text"]}
    assert texto == {3, 7}                # teclado y tele
    assert selected["train/000000000007"]["categories"] == ["dog", "tv"]
    assert selected["train/000000000003"]["file"] == "000000000003.jpg"


def test_reparto_fijo_entre_train_y_test():
    coco = coco_de_prueba(n_extra=96)    # 100 fotos válidas
    a = select_negatives(coco, test_fraction=0.15)
    b = select_negatives(coco, test_fraction=0.15)
    assert a == b
    assert sum(k.startswith("test/") for k in a) == 15
    assert len(a) == 100


def test_fotos_con_vehiculos_y_sus_cajas():
    from prepare_coco_negatives import select_vehicles
    coco = coco_de_prueba()
    coco["annotations"].append({"image_id": 7, "category_id": 2, "bbox": [1, 2, 3, 4], "iscrowd": 1})
    for a in coco["annotations"]:
        a.setdefault("bbox", [10.0, 20.0, 30.0, 40.0])
    selected = select_vehicles(coco, test_fraction=0.0)
    # Con vehículos: 2 (coche) y 5 (camión). La 7 tiene un coche "crowd" (vehículos sin caja): fuera.
    assert sorted(int(k.split("/")[1]) for k in selected) == [2, 5]
    assert selected["train/000000000002"]["vehicles"] == [[10.0, 20.0, 30.0, 40.0]]   # solo el coche, no la persona
