"""Prepara la versión compacta del dataset de matrículas UC3M-LP, leyendo el zip original sin descomprimirlo.

UC3M-LP (Universidad Carlos III de Madrid): 1975 imágenes de 2547 vehículos con matrícula española.
Licencia CC BY 4.0. https://doi.org/10.21950/OS5W4Z · https://zenodo.org/records/17152029
Cita: Ramajo-Ballester, Á., Armingol Moreno, J. M., de la Escalera Hueso, A. "Dual license plate recognition
and visual features encoding for vehicle identification". Robotics and Autonomous Systems 172, 104608 (2024).

El zip pesa 4,5 GB porque las fotos son de 20 Mpx (5184×3888). Este script deja en data/uc3m-lp/ (fuera de
git: son matrículas reales, datos personales) solo lo que hace falta en lab/:
  train/NNNNN.jpg, test/NNNNN.jpg   las imágenes, con el lado largo a UC3M_LP_LONG_SIDE (1280) px
  annotations.json                  por imagen: tamaño, escala aplicada y, por matrícula, su polígono y su caja
                                    (ya escalados), su tipo, la luz (día/noche) y su texto
  plates_112x24.npz                 cada matrícula (su caja alineada con los ejes) recortada y reducida a
                                    112×24 en gris: los positivos del SVM (H5)
Las fotos se decodifican ya reducidas (JPEG permite decodificar a 1/2, 1/4 u 1/8 directamente), lo que es
mucho más rápido: a 1/4 quedan de 1296 px, y las matrículas, de 150–400 px de ancho, de sobra para 112×24.
Después, el zip se puede borrar. Si algún día hace falta otra resolución, se vuelve a descargar y se repite.

lp_id codifica el tipo y la luz: "AN-597*LK*" = tipo A (una fila, fondo blanco), de noche (N; D = de día),
texto "597*LK*" (* = carácter ilegible). Ver https://github.com/ramajoballester/UC3M-LP.

El zip solo se trata como datos: se leen sus .jpg y .json, no se descomprime ni se ejecuta nada de él.

Uso, desde la raíz del repo:
    .venv/Scripts/python -I lab/train/prepare_uc3m_lp.py data/downloads/UC3M-LP.zip
"""

import argparse
import json
import sys
import zipfile
from pathlib import PurePosixPath, Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # para importar anon/ al ejecutarlo como script

from anon import config  # noqa: E402

JPEG_QUALITY = 90
REDUCED = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}


def decode_reduced(data: bytes, original_long_side: int) -> np.ndarray:
    """Decodifica el JPEG ya reducido, con el mayor factor (1, 2, 4 u 8) que aún deja el lado largo ≥ 1280."""
    factor = max(f for f in REDUCED if original_long_side / f >= config.UC3M_LP_LONG_SIDE or f == 1)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), REDUCED[factor])
    if img is None:
        raise ValueError("no es una imagen válida")
    return img


def parse_lp_id(lp_id: str) -> dict:
    """"AN-597*LK*" → tipo "A", luz "N", texto "597*LK*"."""
    head, _, text = lp_id.partition("-")
    return {"lp_id": lp_id, "type": head[:1], "lighting": head[1:2], "text": text}


def poly_box(poly) -> tuple:
    """Caja (x, y, w, h) alineada con los ejes que envuelve el polígono de la matrícula."""
    p = np.asarray(poly, np.float64).reshape(-1, 2)
    x0, y0 = p.min(axis=0)
    x1, y1 = p.max(axis=0)
    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)


def plate_crop(gray: np.ndarray, box) -> np.ndarray | None:
    """La caja de la matrícula, recortada y reducida a la ventana del SVM (112×24) con INTER_AREA."""
    x, y, w, h = box
    x0, y0 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    x1, y1 = min(gray.shape[1], int(np.ceil(x + w))), min(gray.shape[0], int(np.ceil(y + h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return cv2.resize(gray[y0:y1, x0:x1], (config.PLATE_WIN_W, config.PLATE_WIN_H), interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("zip", type=Path, help="UC3M-LP.zip original")
    parser.add_argument("--out", type=Path, default=config.UC3M_LP_DIR)
    args = parser.parse_args()

    annotations = {"source": "UC3M-LP (CC BY 4.0), https://doi.org/10.21950/OS5W4Z",
                   "long_side": config.UC3M_LP_LONG_SIDE, "images": {}}
    crops, crop_ids = [], []
    with zipfile.ZipFile(args.zip) as z:
        names = {PurePosixPath(n): n for n in z.namelist()}
        images = sorted(p for p in names if p.suffix.lower() == ".jpg" and p.parent.name in ("train", "test"))
        for k, path in enumerate(images, 1):
            split, stem = path.parent.name, path.stem
            label_path = path.with_suffix(".json")
            if label_path not in names:
                print(f"  sin anotación: {path}", file=sys.stderr)
                continue
            label = json.loads(z.read(names[label_path]))
            w, h = int(label["imageWidth"]), int(label["imageHeight"])
            reduced = decode_reduced(z.read(names[path]), max(w, h))
            # De coordenadas de la foto original a las de la reducida, y de ahí a las de 1280 px.
            r = reduced.shape[1] / w
            s = min(1.0, config.UC3M_LP_LONG_SIDE / max(reduced.shape[:2]))
            small = reduced if s == 1.0 else cv2.resize(
                reduced, (round(reduced.shape[1] * s), round(reduced.shape[0] * s)), interpolation=cv2.INTER_AREA)
            scale = r * s

            gray = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
            plates = []
            for i, lp in enumerate(label.get("lps", [])):
                box = poly_box(lp["poly_coord"])
                crop = plate_crop(gray, [v * r for v in box])
                if crop is not None:
                    crops.append(crop)
                    crop_ids.append(f"{split}/{stem}/{i}")
                plates.append({
                    **parse_lp_id(lp.get("lp_id", "")),
                    "poly": [[x * scale, y * scale] for x, y in np.asarray(lp["poly_coord"]).reshape(-1, 2)],
                    "box": [v * scale for v in box],
                })

            out_dir = args.out / split
            out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / f"{stem}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            annotations["images"][f"{split}/{stem}"] = {
                "size": [small.shape[1], small.shape[0]], "original_size": [w, h], "scale": scale, "plates": plates,
            }
            if k % 100 == 0 or k == len(images):
                print(f"  {k}/{len(images)}")

    (args.out / "annotations.json").write_text(json.dumps(annotations, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(args.out / f"plates_{config.PLATE_WIN_W}x{config.PLATE_WIN_H}.npz",
                        crops=np.stack(crops), ids=np.array(crop_ids))
    n_plates = sum(len(v["plates"]) for v in annotations["images"].values())
    print(f"{len(annotations['images'])} imágenes, {n_plates} matrículas, {len(crops)} recortes → {args.out}")


if __name__ == "__main__":
    main()
