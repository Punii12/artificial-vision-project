"""Entrena el SVM lineal de matrículas sobre HOG (H5, CLAUDE.md §5.3) y lo exporta para la app.

Datos: la versión compacta de UC3M-LP (lab/train/prepare_uc3m_lp.py), SOLO el conjunto de entrenamiento; el de
test queda para medir (lab/eval/plate_detect.py).
- Positivos: los recortes de las matrículas a 112×24 (plates_112x24.npz).
- Negativos: ventanas al azar de las fotos, de varios tamaños, que no se solapan con ninguna matrícula
  (IoU < PLATE_NEG_MAX_IOU), reducidas a 112×24.
- Descriptores: anon/hog.py (HOG a mano, igual que cv2.HOGDescriptor: test_hog.py).
- SVM: LinearSVC. Puntuación = w·x + b; la clase positiva es la matrícula.
- Hard negative mining: se pasa el detector (cv2.HOGDescriptor con setSVMDetector([w…, b]), lo mismo que hará
  la app) por las fotos de entrenamiento; sus falsos positivos se añaden como negativos y se reentrena.

Exporta models/plate_hog_svm.json (fuera de git), con la geometría del HOG dentro (ARCHITECTURE §5):
  {"win": [112, 24], "block": [16, 16], "stride": [8, 8], "cell": [8, 8], "nbins": 9,
   "detector": [w0, …, w935, b], "hit_threshold": 0.0}

Uso, desde la raíz del repo:
    .venv/Scripts/python -I -X utf8 lab/train/train_plate_svm.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # para importar anon/ al ejecutarlo como script

from anon import config  # noqa: E402
from anon.boxes import iou  # noqa: E402
from anon.hog import PLATE, hog  # noqa: E402

CHUNK = 1000          # ventanas por tanda al calcular HOG (para no llenar la memoria)


def load_split(split: str):
    data = json.loads((config.UC3M_LP_DIR / "annotations.json").read_text(encoding="utf-8"))["images"]
    return {k: v for k, v in data.items() if k.startswith(split + "/")}


def descriptors(windows: np.ndarray) -> np.ndarray:
    return np.concatenate([hog(windows[i:i + CHUNK], PLATE) for i in range(0, len(windows), CHUNK)])


def crop_window(gray: np.ndarray, box) -> np.ndarray:
    x, y, w, h = (int(round(v)) for v in box)
    return cv2.resize(gray[y:y + h, x:x + w], PLATE.win, interpolation=cv2.INTER_AREA)


def random_negatives(images: dict, per_image: int, rng) -> np.ndarray:
    """Ventanas de proporción 112:24 al azar, de 0,5 a 3 veces la ventana, lejos de las matrículas."""
    out = []
    win_w, win_h = PLATE.win
    for key, entry in images.items():
        gray = cv2.imread(str(config.UC3M_LP_DIR / f"{key}.jpg"), cv2.IMREAD_GRAYSCALE)
        H, W = gray.shape
        plates = [p["box"] for p in entry["plates"]]
        got = tries = 0
        while got < per_image and tries < per_image * 20:
            tries += 1
            s = rng.uniform(0.5, 3.0)
            w, h = win_w * s, win_h * s
            if w >= W or h >= H:
                continue
            box = (rng.uniform(0, W - w), rng.uniform(0, H - h), w, h)
            if all(iou(box, p) < config.PLATE_NEG_MAX_IOU for p in plates):
                out.append(crop_window(gray, box))
                got += 1
    return np.stack(out)


def train(X: np.ndarray, y: np.ndarray):
    svm = LinearSVC(C=config.PLATE_SVM_C, class_weight="balanced", max_iter=20000)
    svm.fit(X, y)
    return svm.coef_.ravel().astype(np.float32), float(svm.intercept_[0])


def detector(w: np.ndarray, b: float) -> cv2.HOGDescriptor:
    d = cv2.HOGDescriptor(*PLATE.cv2_args())
    d.setSVMDetector(np.append(w, b).astype(np.float32))
    return d


def hard_negatives(images: dict, w, b, per_image: int, rng) -> np.ndarray:
    """Falsos positivos del detector actual en las fotos de entrenamiento (los de más puntuación)."""
    d = detector(w, b)
    out = []
    for key, entry in images.items():
        gray = cv2.imread(str(config.UC3M_LP_DIR / f"{key}.jpg"), cv2.IMREAD_GRAYSCALE)
        found, scores = d.detectMultiScale(gray, hitThreshold=0.0, winStride=(config.PLATE_HOG_STRIDE,) * 2,
                                           scale=config.PLATE_HOG_SCALE, groupThreshold=0)
        plates = [p["box"] for p in entry["plates"]]
        false_pos = [(float(s), tuple(r)) for r, s in zip(found, np.ravel(scores))
                     if all(iou(tuple(r), p) < config.PLATE_NEG_MAX_IOU for p in plates)]
        for _, box in sorted(false_pos, reverse=True)[:per_image]:
            out.append(crop_window(gray, box))
    return np.stack(out) if out else np.zeros((0, PLATE.win[1], PLATE.win[0]), np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=config.PLATE_MODEL)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()

    images = load_split("train")
    npz = np.load(config.UC3M_LP_DIR / f"plates_{PLATE.win[0]}x{PLATE.win[1]}.npz")
    positives = npz["crops"][np.char.startswith(npz["ids"].astype(str), "train/")]
    negatives = random_negatives(images, config.PLATE_NEG_PER_IMAGE, rng)
    print(f"{len(images)} imágenes de entrenamiento: {len(positives)} positivos, {len(negatives)} negativos al azar")

    Xp, Xn = descriptors(positives), descriptors(negatives)
    w, b = train(np.vstack([Xp, Xn]), np.r_[np.ones(len(Xp)), np.zeros(len(Xn))])
    print(f"  ronda 0: {time.perf_counter() - t0:.0f} s")

    for r in range(1, config.PLATE_MINING_ROUNDS + 1):
        hard = hard_negatives(images, w, b, config.PLATE_MINING_PER_IMAGE, rng)
        Xn = np.vstack([Xn, descriptors(hard)]) if len(hard) else Xn
        w, b = train(np.vstack([Xp, Xn]), np.r_[np.ones(len(Xp)), np.zeros(len(Xn))])
        print(f"  ronda {r}: +{len(hard)} negativos difíciles ({len(Xn)} en total), {time.perf_counter() - t0:.0f} s")

    scores_p, scores_n = Xp @ w + b, Xn @ w + b
    print(f"  en entrenamiento: {np.mean(scores_p >= 0):.1%} de positivos y {np.mean(scores_n >= 0):.1%} de negativos ≥ 0")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model = {"win": list(PLATE.win), "block": list(PLATE.block), "stride": list(PLATE.stride),
             "cell": list(PLATE.cell), "nbins": PLATE.nbins, "detector": [float(v) for v in np.append(w, b)],
             "hit_threshold": 0.0}
    args.out.write_text(json.dumps(model), encoding="utf-8")
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
