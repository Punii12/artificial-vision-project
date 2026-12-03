"""¿Cuántas matrículas reales salen como candidatas? (H5, CLAUDE.md §5.3: si no salen, el SVM no puede arreglarlo).

Con la versión compacta de UC3M-LP (lab/train/prepare_uc3m_lp.py), cada imagen se reduce al lado largo
pedido, se buscan candidatas (anon/plates.py) y se compara con las matrículas anotadas:
  recall        matrículas con alguna candidata de IoU ≥ 0,5
  cobertura     fracción media de cada matrícula que cubre su mejor candidata
  candidatas    por imagen (lo que tendrá que descartar el SVM)

Uso, desde la raíz del repo:
    .venv/Scripts/python -I lab/eval/plate_recall.py                 # test, a 640 y a 320
    .venv/Scripts/python -I lab/eval/plate_recall.py --split train --long-side 640 480 320
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # para importar anon/ al ejecutarlo como script

from anon import config  # noqa: E402
from anon.boxes import iou, scale_box  # noqa: E402
from anon.plates import plate_candidates  # noqa: E402

MIN_IOU = 0.5


def coverage(plate, box) -> float:
    """Fracción del área de la matrícula que queda dentro de la caja."""
    px, py, pw, ph = plate
    bx, by, bw, bh = box
    iw = min(px + pw, bx + bw) - max(px, bx)
    ih = min(py + ph, by + bh) - max(py, by)
    return max(0.0, iw) * max(0.0, ih) / (pw * ph) if iw > 0 and ih > 0 else 0.0


def evaluate(dataset: Path, split: str, long_side: int, limit: int = 0) -> dict:
    annotations = json.loads((dataset / "annotations.json").read_text(encoding="utf-8"))["images"]
    keys = sorted(k for k in annotations if k.startswith(split + "/"))
    if limit:
        keys = keys[:limit]
    found = plates = candidates = 0
    coverages = []
    elapsed = 0.0
    for key in keys:
        entry = annotations[key]
        gray = cv2.imread(str(dataset / f"{key}.jpg"), cv2.IMREAD_GRAYSCALE)
        h, w = gray.shape
        s = min(1.0, long_side / max(w, h))
        small = gray if s == 1.0 else cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        t = time.perf_counter()
        boxes = plate_candidates(small).boxes
        elapsed += time.perf_counter() - t
        candidates += len(boxes)
        for plate in entry["plates"]:
            target = scale_box(plate["box"], s, s)
            plates += 1
            found += any(iou(b, target) >= MIN_IOU for b in boxes)
            coverages.append(max((coverage(target, b) for b in boxes), default=0.0))
    n = max(1, len(keys))
    return {"split": split, "long_side": long_side, "images": len(keys), "plates": plates,
            "recall": found / max(1, plates), "coverage": float(np.mean(coverages)) if coverages else 0.0,
            "candidates_per_image": candidates / n, "ms_per_image": 1000 * elapsed / n}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", type=Path, default=config.UC3M_LP_DIR)
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument("--long-side", type=int, nargs="+", default=[640, 320])
    parser.add_argument("--limit", type=int, default=0, help="solo las primeras N imágenes (0 = todas)")
    args = parser.parse_args()
    for long_side in args.long_side:
        r = evaluate(args.dataset, args.split, long_side, args.limit)
        print(f"{r['split']} a {long_side} px: {r['images']} imágenes, {r['plates']} matrículas · "
              f"recall {r['recall']:.1%} · cobertura {r['coverage']:.1%} · "
              f"{r['candidates_per_image']:.1f} candidatas/imagen · {r['ms_per_image']:.0f} ms/imagen (NumPy)")


if __name__ == "__main__":
    main()
