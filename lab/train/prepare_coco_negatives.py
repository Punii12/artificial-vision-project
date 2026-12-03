"""Prepara las fotos de COCO val2017 que usa la CNN de matrículas, leyendo los zips originales sin descomprimirlos:
los negativos (fotos sin vehículos) y, para su cabeza de vehículos, las fotos con vehículos y sus cajas.

Por qué: UC3M-LP solo tiene calles con coches, así que la red nunca había visto una escena sin matrículas. En el
móvil, una pantalla con texto o un teclado daban falsos positivos sin parar (H5, 2026-12-03). COCO tiene muchas
escenas de interior con teclados, portátiles, teles, libros y carteles, a ~640 px como el fotograma de la app.

COCO (Common Objects in Context), val2017: 5000 fotos. Las anotaciones tienen licencia CC BY 4.0; las fotos son
de Flickr, cada una con su licencia (https://cocodataset.org/#termsofuse).
Cita: Lin, T.-Y. et al. "Microsoft COCO: Common Objects in Context". ECCV 2014.

Se quedan las fotos sin ningún objeto de las categorías de VEHICLES, que llevan matrícula, ni de STREET, que son
calles donde puede haber un coche sin anotar. Se copian tal cual (sin recomprimir) a data/coco-neg/ (fuera de
git: tienen caras reales):
  train/NNNNNNNNNNNN.jpg, test/NNNNNNNNNNNN.jpg
  negatives.json   por imagen: tamaño, categorías y si tiene texto probable (TEXT: teclados, pantallas, libros…)
Las fotos con vehículos (y ninguna región "crowd" de vehículos, que serían vehículos sin caja) van a
data/coco-cars/, con vehicles.json: por imagen, su tamaño y las cajas (x, y, w, h) de sus vehículos. Sus
matrículas no están anotadas: la CNN solo aprende de ellas a encontrar vehículos.
Después, los zips se pueden borrar.

Los zips solo se tratan como datos: se leen el .json y los .jpg (comprobando que se decodifican), no se
descomprime ni se ejecuta nada de ellos.

Uso, desde la raíz del repo:
    .venv/Scripts/python -I -X utf8 lab/train/prepare_coco_negatives.py data/coco-zip/val2017.zip data/coco-zip/annotations_trainval2017.zip
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # para importar anon/ al ejecutarlo como script

from anon import config  # noqa: E402

ANNOTATIONS_MEMBER = "annotations/instances_val2017.json"
VEHICLES = {"car", "motorcycle", "bus", "truck"}
STREET = {"traffic light", "stop sign", "parking meter", "fire hydrant"}
TEXT = {"keyboard", "laptop", "tv", "book", "cell phone", "remote", "clock"}


def select_negatives(coco: dict, test_fraction: float, seed: int = 0) -> dict:
    """{"train/<id>" | "test/<id>": {"file", "size", "categories", "text"}} con las fotos sin VEHICLES ni STREET.

    El reparto entre train y test es al azar pero fijo (semilla), sobre las fotos ordenadas por id."""
    names = {c["id"]: c["name"] for c in coco["categories"]}
    cats = {img["id"]: set() for img in coco["images"]}
    for a in coco["annotations"]:
        cats[a["image_id"]].add(names[a["category_id"]])
    keep = sorted((img for img in coco["images"] if not cats[img["id"]] & (VEHICLES | STREET)), key=lambda i: i["id"])
    n_test = round(len(keep) * test_fraction)
    test_ids = {keep[i]["id"] for i in np.random.default_rng(seed).permutation(len(keep))[:n_test]}
    out = {}
    for img in keep:
        split = "test" if img["id"] in test_ids else "train"
        out[f"{split}/{img['id']:012d}"] = {"file": img["file_name"], "size": [img["width"], img["height"]],
                                           "categories": sorted(cats[img["id"]]),
                                           "text": bool(cats[img["id"]] & TEXT)}
    return out


def select_vehicles(coco: dict, test_fraction: float, seed: int = 0) -> dict:
    """{"train/<id>" | "test/<id>": {"file", "size", "vehicles": [[x, y, w, h], …]}} con las fotos que tienen algún
    vehículo (VEHICLES) y ninguna región "crowd" de vehículos. Reparto fijo entre train y test, como los negativos."""
    names = {c["id"]: c["name"] for c in coco["categories"]}
    boxes = {img["id"]: [] for img in coco["images"]}
    crowd = set()
    for a in coco["annotations"]:
        if names[a["category_id"]] not in VEHICLES:
            continue
        if a.get("iscrowd", 0):
            crowd.add(a["image_id"])
        else:
            boxes[a["image_id"]].append([round(v, 2) for v in a["bbox"]])
    keep = sorted((img for img in coco["images"] if boxes[img["id"]] and img["id"] not in crowd), key=lambda i: i["id"])
    n_test = round(len(keep) * test_fraction)
    test_ids = {keep[i]["id"] for i in np.random.default_rng(seed).permutation(len(keep))[:n_test]}
    return {f"{'test' if img['id'] in test_ids else 'train'}/{img['id']:012d}":
            {"file": img["file_name"], "size": [img["width"], img["height"]], "vehicles": boxes[img["id"]]}
            for img in keep}


def copy_images(z: zipfile.ZipFile, selected: dict, out_dir: Path) -> list:
    """Copia las fotos (sin recomprimir) y devuelve las que no se decodifican, que se quitan de `selected`."""
    for split in ("train", "test"):
        (out_dir / split).mkdir(parents=True, exist_ok=True)
    members = {PurePosixPath(n).name: n for n in z.namelist() if n.lower().endswith(".jpg")}
    bad = []
    for key, entry in selected.items():
        data = z.read(members[entry["file"]])
        if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
            bad.append(key)
            continue
        (out_dir / f"{key}.jpg").write_bytes(data)
    for key in bad:
        del selected[key]
    return bad


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("images_zip", type=Path, help="val2017.zip")
    parser.add_argument("annotations_zip", type=Path, help="annotations_trainval2017.zip")
    args = parser.parse_args()

    with zipfile.ZipFile(args.annotations_zip) as z:
        coco = json.loads(z.read(ANNOTATIONS_MEMBER))
    selected = select_negatives(coco, config.COCO_NEG_TEST_FRACTION)
    vehicles = select_vehicles(coco, config.COCO_NEG_TEST_FRACTION)

    with zipfile.ZipFile(args.images_zip) as z:
        bad = copy_images(z, selected, config.COCO_NEG_DIR) + copy_images(z, vehicles, config.COCO_CARS_DIR)
    (config.COCO_NEG_DIR / "negatives.json").write_text(
        json.dumps({"source": "COCO val2017", "images": selected}, indent=1), encoding="utf-8")
    (config.COCO_CARS_DIR / "vehicles.json").write_text(
        json.dumps({"source": "COCO val2017", "images": vehicles}, indent=1), encoding="utf-8")

    for split in ("train", "test"):
        part = [v for k, v in selected.items() if k.startswith(split + "/")]
        cars = [v for k, v in vehicles.items() if k.startswith(split + "/")]
        print(f"{split}: {len(part)} fotos sin vehículos ({sum(v['text'] for v in part)} con texto probable) · "
              f"{len(cars)} con vehículos ({sum(len(v['vehicles']) for v in cars)} vehículos)")
    print(f"de {len(coco['images'])} en COCO val2017 · {len(bad)} descartadas por no decodificarse · → "
          f"{config.COCO_NEG_DIR}, {config.COCO_CARS_DIR}")


if __name__ == "__main__":
    main()
