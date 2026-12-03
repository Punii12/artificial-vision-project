"""Calibra el umbral de SFace de la lista blanca (H7) con LFW, a distintas distancias.

Por qué: en la app, el umbral (coseno ≥ SFACE_COSINE_THRESHOLD) se puso a ciegas, más estricto que el de
opencv_zoo (0,363). En el móvil, a poca distancia ya no reconoce a quien está en la lista. Bajarlo sin medir
podría destapar a desconocidos, que es el error grave (principio 7). Aquí se mide.

Datos: LFW (Labeled Faces in the Wild), las fotos originales de 250×250, descargadas con scikit-learn a
data/lfw/ (fuera de git: son caras reales). pairs.txt trae 3000 parejas de la misma persona y 3000 de personas
distintas; además se toman IMPOSTOR_PAIRS parejas al azar entre personas distintas, para estimar FAR muy bajos.

Distancia simulada: cada foto se reduce hasta que su cara mida W px de ancho (como en el fotograma de 640 a
distintas distancias: ~75 px a 1 m, ~37 px a 2 m), se vuelve a detectar con YuNet (como en la app; a veces falla)
y se calcula la firma con SFace sobre esa foto reducida. Dos escenarios:
- "iguales": las dos caras de la pareja a W px;
- "alta de cerca": una a su tamaño original (como en el alta, de cerca) y la otra a W px (como al reconocer).

Para cada W: el umbral que da un FAR (parejas de distintos por encima) de 0,1 % y de 0,01 %, la TAR (parejas de
la misma persona por encima) con ese umbral, y cómo quedan los umbrales 0,363 y 0,5.

Las firmas se guardan en data/lfw/sface_embeddings.npz para no recalcularlas.

Uso, desde la raíz del repo:
    .venv/Scripts/python -I -X utf8 lab/eval/sface_calibration.py
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # para importar anon/

from anon import config  # noqa: E402

FACE_WIDTHS = (32, 40, 50, 64, 80, 0)        # 0 = el tamaño original de LFW (~110 px)
IMPOSTOR_PAIRS = 300_000
FAR_TARGETS = (1e-3, 1e-4)
THRESHOLDS = (0.363, 0.4, 0.45, 0.5)


def read_pairs(path: Path):
    """(misma persona [(imagen, imagen)], personas distintas [(imagen, imagen)]), con las imágenes como 'Nombre/n'."""
    lines = path.read_text(encoding="utf-8").split("\n")
    same, diff = [], []
    for line in lines[1:]:
        parts = line.split()
        if len(parts) == 3:
            same.append((f"{parts[0]}/{int(parts[1])}", f"{parts[0]}/{int(parts[2])}"))
        elif len(parts) == 4:
            diff.append((f"{parts[0]}/{int(parts[1])}", f"{parts[2]}/{int(parts[3])}"))
    return same, diff


def image_path(key: str) -> Path:
    name, n = key.split("/")
    return config.LFW_DIR / "lfw" / name / f"{name}_{int(n):04d}.jpg"


def central_face(detector, img):
    """La detección de YuNet más cercana al centro de la imagen (en LFW, la cara está centrada), o None."""
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)
    if faces is None or len(faces) == 0:
        return None
    centers = faces[:, 0:2] + faces[:, 2:4] / 2
    return faces[int(np.argmin(np.sum((centers - [w / 2, h / 2]) ** 2, axis=1)))]


def embed_all(keys, widths):
    """Firmas {(imagen, W): vector o None} (None: YuNet no encuentra la cara a ese tamaño)."""
    detector = cv2.FaceDetectorYN.create(str(config.YUNET_MODEL), "", (250, 250), config.YUNET_SCORE_THRESHOLD,
                                         config.YUNET_NMS_THRESHOLD, config.YUNET_TOP_K)
    sface = cv2.FaceRecognizerSF.create(str(config.SFACE_MODEL), "")
    out = {}
    t0 = time.perf_counter()
    for i, key in enumerate(keys):
        img = cv2.imread(str(image_path(key)), cv2.IMREAD_COLOR)
        full = central_face(detector, img)
        for w in widths:
            face, src = full, img
            if w and full is not None:
                s = w / full[2]
                src = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))),
                                 interpolation=cv2.INTER_AREA)
                face = central_face(detector, src)
            if face is None:
                out[(key, w)] = None
                continue
            out[(key, w)] = sface.feature(sface.alignCrop(src, face)).flatten().astype(np.float32)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(keys)} imágenes ({time.perf_counter() - t0:.0f} s)", flush=True)
    return out


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def scores(emb, pairs, wa, wb):
    """Cosenos de las parejas con firma en los dos tamaños, y cuántas se pierden (YuNet no ve alguna cara)."""
    s, missed = [], 0
    for a, b in pairs:
        ea, eb = emb.get((a, wa)), emb.get((b, wb))
        if ea is None or eb is None:
            missed += 1
            continue
        s.append(cosine(ea, eb))
    return np.array(s), missed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    same, diff = read_pairs(config.LFW_DIR / "pairs.txt")
    keys = sorted({k for p in same + diff for k in p})
    cache = config.LFW_DIR.parent / "sface_embeddings.npz"
    if cache.is_file():
        data = np.load(cache, allow_pickle=True)
        emb = dict(zip([tuple(k) for k in data["keys"]], data["vectors"]))
        print(f"firmas de {cache}")
    else:
        print(f"{len(keys)} imágenes × {len(FACE_WIDTHS)} tamaños: calculando firmas…", flush=True)
        emb = embed_all(keys, FACE_WIDTHS)
        np.savez(cache, keys=np.array(list(emb.keys()), dtype=object), vectors=np.array(list(emb.values()), dtype=object),
                 allow_pickle=True)

    # Parejas de distintos al azar (personas distintas), además de las de pairs.txt.
    rng = np.random.default_rng(args.seed)
    names = np.array([k.split("/")[0] for k in keys])
    a, b = rng.integers(0, len(keys), IMPOSTOR_PAIRS), rng.integers(0, len(keys), IMPOSTOR_PAIRS)
    ok = names[a] != names[b]
    impostors = diff + [(keys[i], keys[j]) for i, j in zip(a[ok], b[ok])]

    print(f"\nLFW: {len(same)} parejas de la misma persona, {len(impostors)} de distintas "
          f"({len(diff)} de pairs.txt + al azar)")
    for scenario in ("iguales", "alta de cerca"):
        print(f"\n{scenario}: cara a W px" + (" (la otra, a su tamaño original)" if scenario != "iguales" else ""))
        print("   W    | YuNet ve | umbral FAR 0,1 % → TAR | umbral FAR 0,01 % → TAR | " +
              " | ".join(f"{t}: TAR · FAR" for t in THRESHOLDS))
        for w in FACE_WIDTHS:
            wa = w if scenario == "iguales" else 0
            gen, missed = scores(emb, same, wa, w)
            imp, _ = scores(emb, impostors, wa, w)
            seen = 1 - missed / len(same)
            cols = []
            for far in FAR_TARGETS:
                thr = float(np.quantile(imp, 1 - far))
                cols.append(f"{thr:.3f} → {np.mean(gen >= thr):5.1%}")
            fixed = " | ".join(f"{np.mean(gen >= t):5.1%} · {np.mean(imp >= t):.3%}" for t in THRESHOLDS)
            label = "orig." if w == 0 else f"{w:3d} px"
            print(f"  {label} | {seen:7.1%} | {cols[0]:22s} | {cols[1]:23s} | {fixed}")


if __name__ == "__main__":
    main()
