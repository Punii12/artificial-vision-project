"""CNN pequeña para detectar matrículas y vehículos (H5): CenterNet sobre MobileNetV3-small, entrenada con UC3M-LP.

Arquitectura:
- Columna vertebral: las capas 0–11 de torchvision.models.mobilenet_v3_small, preentrenadas en ImageNet
  (licencia BSD-3): características a pasos 8 (24 canales), 16 (48) y 32 (96). Se omite la última capa
  (576 canales), la más pesada.
- Pirámide de características (FPN): cada nivel a 64 canales con una convolución 1×1; el de paso 32 se
  amplía ×2 y se suma al de 16, y este, ampliado, al de 8.
- Cabezas de matrículas sobre el paso 8: heatmap (1 canal, sigmoide), size (2: log del ancho y del alto, en
  celdas) y offset (2: posición del centro dentro de la celda). Ver anon/centernet.py.
- Cabezas de vehículos (rama matriculas-coches) sobre el paso 16, más barato: los vehículos son grandes.
  car_heatmap, car_size y car_offset, igual que las de matrículas. Así una sola pasada da vehículos y
  matrículas, y NanoDet no tiene que ir en el móvil: aquí hace de profesor (lab/train/label_uc3m_vehicles.py).
  Con vehicles=False, la red es la de antes (v2), solo con matrículas.
- La red recibe RGB en 0–255 y normaliza ella misma (media y desviación de ImageNet), para que la app solo
  tenga que pasarle el fotograma. Totalmente convolucional: vale cualquier tamaño múltiplo de 32.

Entrenamiento (con el conjunto de train de UC3M-LP y los negativos de COCO; de cada uno se aparta un 10 % para
validar):
- Cada foto se ve a un zoom al azar entre 0,6 y 1,5 respecto al fotograma de la app (en UC3M-LP, a 1280 px, es
  una escala de 0,3 a 0,75) y se recorta un trozo de 384×288. Las primeras capas de MobileNet (bordes y
  texturas) no se entrenan: más rápido en CPU.
- Negativos: fotos de COCO sin vehículos (lab/train/prepare_coco_negatives.py), un tercio de las de UC3M-LP en
  cada época, distintas cada vez; las que tienen texto probable (teclados, pantallas, libros…) salen 3× más.
  Sin ellos, UC3M-LP solo enseña calles con coches, y en el móvil el texto y los teclados daban falsos
  positivos sin parar. Su heatmap objetivo es todo 0.
- Aumentos: brillo, contraste y saturación; a veces gris o desenfoque; y recuadros grises lisos al azar. Esto
  último es porque el propio dataset tapa algunos caracteres de cada matrícula con un recuadro gris: sin
  este aumento, la red podría aprender que "recuadro gris = matrícula".
- Pérdida de CenterNet: focal en el heatmap y L1 en size y offset, solo en los centros; la de matrículas más la
  de vehículos.
- Vehículos: en UC3M-LP, los que etiqueta NanoDet; en COCO, las fotos con vehículos y sus cajas reales
  (VEHICLE_COCO_PER_EPOCH por época). En esas fotos de COCO las matrículas no están anotadas: la pérdida de
  matrículas no cuenta en ellas.
- --init parte de los pesos de otra red (por ejemplo, la v2): se cargan los que encajan.

Al final de cada época guarda el estado completo en models/plate_cnn_last.pt: si se interrumpe (por ejemplo,
al apagar el ordenador), --resume sigue desde la última época terminada. El mejor modelo según la validación
va a models/plate_cnn.pt.

Uso, desde la raíz del repo (~2 min por época en CPU, enchufado; ~80 min en total):
    .venv/Scripts/python -I -X utf8 lab/train/plate_cnn.py
    .venv/Scripts/python -I -X utf8 lab/train/plate_cnn.py --resume      # seguir tras una interrupción
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # para importar anon/ al ejecutarlo como script

from anon import config  # noqa: E402
from anon.centernet import make_targets  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PAD_VALUE = 114               # relleno gris al recortar fuera de la foto
HEAT_BIAS = -2.19             # sigmoide(−2,19) ≈ 0,1: al empezar, el heatmap casi todo bajo (CenterNet)


# --- Red ---

class PlateNet(nn.Module):
    def __init__(self, pretrained: bool = True, channels: int = config.PLATE_CNN_FPN_CHANNELS, vehicles: bool = True):
        super().__init__()
        self.vehicles = vehicles
        weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        features = torchvision.models.mobilenet_v3_small(weights=weights).features
        self.s8, self.s16, self.s32 = features[:4], features[4:9], features[9:12]
        self.lat8, self.lat16, self.lat32 = (nn.Conv2d(c, channels, 1) for c in (24, 48, 96))

        def head(out):
            return nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(channels, out, 1))
        self.heat, self.size, self.offset = head(1), head(2), head(2)
        nn.init.constant_(self.heat[-1].bias, HEAT_BIAS)
        if vehicles:
            self.car_heat, self.car_size, self.car_offset = head(1), head(2), head(2)
            nn.init.constant_(self.car_heat[-1].bias, HEAT_BIAS)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255)

    def forward(self, rgb):
        x = (rgb - self.mean) / self.std
        c8 = self.s8(x)
        c16 = self.s16(c8)
        c32 = self.s32(c16)
        p16 = self.lat16(c16) + F.interpolate(self.lat32(c32), scale_factor=2.0, mode="nearest")
        p8 = self.lat8(c8) + F.interpolate(p16, scale_factor=2.0, mode="nearest")
        plates = (torch.sigmoid(self.heat(p8)), self.size(p8), self.offset(p8))
        if not self.vehicles:
            return plates
        return plates + (torch.sigmoid(self.car_heat(p16)), self.car_size(p16), self.car_offset(p16))


def focal_loss(pred, gt, mask, valid=None):
    """La focal de CenterNet: los centros (gt = 1) cuentan como positivos; el resto, como negativos con un peso
    que baja cerca de los centros ((1 − gt)⁴). `valid` (una por imagen): las imágenes con False no cuentan."""
    pred = pred.clamp(1e-4, 1 - 1e-4)
    pos = mask.float()
    w = 1.0 if valid is None else valid.float().view(-1, 1, 1)
    pos_loss = torch.log(pred) * (1 - pred) ** 2 * pos
    neg_loss = torch.log(1 - pred) * pred ** 2 * (1 - gt) ** 4 * (1 - pos) * w
    return -(pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1)


def centernet_loss(heat, size, offset, heat_t, size_t, offset_t, mask, valid=None):
    m = mask.unsqueeze(1).float()
    n = mask.sum().clamp(min=1)
    size_l = (torch.abs(size - size_t) * m).sum() / n
    offset_l = (torch.abs(offset - offset_t) * m).sum() / n
    return focal_loss(heat[:, 0], heat_t, mask, valid) + size_l + offset_l


def loss_fn(outputs, heat_t, size_t, offset_t, mask, plate_valid=None, car_targets=None):
    """Matrículas (solo en las imágenes con `plate_valid`) + vehículos, si la red los tiene."""
    loss = centernet_loss(*outputs[:3], heat_t, size_t, offset_t, mask, plate_valid)
    if len(outputs) == 6 and car_targets is not None:
        loss = loss + centernet_loss(*outputs[3:], *car_targets)
    return loss


# --- Datos ---

def load_images(split: str) -> dict:
    data = json.loads((config.UC3M_LP_DIR / "annotations.json").read_text(encoding="utf-8"))["images"]
    return {k: v for k, v in data.items() if k.startswith(split + "/")}


def plate_items(split: str) -> list:
    """Fotos de UC3M-LP como (ruta, matrículas, vehículos, peso), con las cajas en px de esa foto, ordenadas.
    Los vehículos son los que etiquetó NanoDet (lab/train/label_uc3m_vehicles.py), o ninguno si no se ha hecho."""
    path = config.UC3M_LP_DIR / "vehicles.json"
    vehicles = json.loads(path.read_text(encoding="utf-8"))["images"] if path.is_file() else {}
    return [(config.UC3M_LP_DIR / f"{k}.jpg", [tuple(p["box"]) for p in v["plates"]],
             [tuple(b) for b in vehicles.get(k, {}).get("vehicles", [])], 1.0)
            for k, v in sorted(load_images(split).items())]


def coco_vehicle_items(split: str) -> list:
    """Fotos de COCO con vehículos como (ruta, None, vehículos, peso): None = matrículas sin anotar."""
    path = config.COCO_CARS_DIR / "vehicles.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))["images"]
    return [(config.COCO_CARS_DIR / f"{k}.jpg", None, [tuple(b) for b in v["vehicles"]], 1.0)
            for k, v in sorted(data.items()) if k.startswith(split + "/")]


def negative_items(split: str) -> list:
    """Fotos de COCO sin vehículos como (ruta, [], peso); las que tienen texto probable pesan más. Vacío si no
    se ha ejecutado prepare_coco_negatives.py."""
    path = config.COCO_NEG_DIR / "negatives.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))["images"]
    return [(config.COCO_NEG_DIR / f"{k}.jpg", [], [], config.PLATE_CNN_NEG_TEXT_WEIGHT if v["text"] else 1.0)
            for k, v in sorted(data.items()) if k.startswith(split + "/")]


def pick_negatives(pool: list, n: int, rng) -> list:
    """n negativos distintos al azar, con probabilidad proporcional a su peso."""
    if not pool or n <= 0:
        return []
    w = np.array([item[-1] for item in pool])
    return [pool[i] for i in rng.choice(len(pool), size=min(n, len(pool)), replace=False, p=w / w.sum())]


def augment(img: np.ndarray, rng) -> np.ndarray:
    """Color, gris, desenfoque y recuadros grises lisos (img: RGB uint8)."""
    f = img.astype(np.float32)
    f = (f - 128) * rng.uniform(0.7, 1.3) + 128 + rng.uniform(-30, 30)            # contraste y brillo
    gray = f.mean(axis=2, keepdims=True)
    f = gray + (f - gray) * rng.uniform(0.6, 1.4)                                # saturación
    if rng.random() < 0.1:
        f = np.repeat(f.mean(axis=2, keepdims=True), 3, axis=2)
    img = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
    for _ in range(rng.integers(0, 5)):                                          # recuadros grises lisos
        w, h = int(rng.uniform(6, 20)), int(rng.uniform(8, 24))
        x, y = int(rng.integers(0, img.shape[1] - w)), int(rng.integers(0, img.shape[0] - h))
        img[y:y + h, x:x + w] = int(rng.integers(60, 200))
    return img


def visible_in_crop(box, w: int, h: int, min_fraction: float = config.VEHICLE_MIN_VISIBLE):
    """La parte de `box` dentro de [0, w) × [0, h), o None si queda menos de `min_fraction` de su área."""
    x0, y0 = max(0.0, box[0]), max(0.0, box[1])
    x1, y1 = min(float(w), box[0] + box[2]), min(float(h), box[1] + box[3])
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) < min_fraction * box[2] * box[3]:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def sample(path: Path, boxes, vehicles: list, weight: float, train: bool, rng):
    """Para una foto: imagen (3 × H × W, float32 en 0–255), mapas objetivo de las matrículas, si es un negativo,
    si sus matrículas cuentan, y mapas objetivo de los vehículos (paso 16).

    La foto se ve a un zoom respecto al fotograma de la app (1 = lado largo de PLATE_CNN_INPUT_LONG_SIDE): al
    azar al entrenar, 1 al validar. Así da igual que UC3M-LP esté a 1280 px y COCO a 640. Un negativo no tiene
    cajas: su heatmap objetivo es todo 0 y la pérdida solo castiga los picos. `boxes` None: matrículas sin
    anotar (no cuentan). Los vehículos que se salen del recorte se recortan con él. `weight` no se usa aquí
    (ver pick_negatives)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    zoom = rng.uniform(config.PLATE_CNN_ZOOM_MIN, config.PLATE_CNN_ZOOM_MAX) if train else 1.0
    scale = zoom * config.PLATE_CNN_INPUT_LONG_SIDE / max(rgb.shape[:2])
    rgb = cv2.resize(rgb, (round(rgb.shape[1] * scale), round(rgb.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    plate_valid = boxes is not None
    negative = plate_valid and not boxes
    boxes = [tuple(v * scale for v in b) for b in (boxes or [])]
    vehicles = [tuple(v * scale for v in b) for b in vehicles]

    cw, ch = config.PLATE_CNN_CROP_W, config.PLATE_CNN_CROP_H
    canvas = np.full((ch, cw, 3), PAD_VALUE, np.uint8)
    x0 = int(rng.integers(0, max(1, rgb.shape[1] - cw + 1))) if train else max(0, (rgb.shape[1] - cw) // 2)
    y0 = int(rng.integers(0, max(1, rgb.shape[0] - ch + 1))) if train else max(0, (rgb.shape[0] - ch) // 2)
    crop = rgb[y0:y0 + ch, x0:x0 + cw]
    canvas[:crop.shape[0], :crop.shape[1]] = crop
    if train:
        canvas = augment(canvas, rng)
    boxes = [(x - x0, y - y0, w, h) for x, y, w, h in boxes]
    heat, size, offset, mask = make_targets(boxes, cw // config.PLATE_CNN_STRIDE, ch // config.PLATE_CNN_STRIDE,
                                            config.PLATE_CNN_STRIDE)
    vs = config.VEHICLE_CNN_STRIDE
    vehicles = [v for v in (visible_in_crop((x - x0, y - y0, w, h), cw, ch) for x, y, w, h in vehicles) if v]
    car = make_targets(vehicles, cw // vs, ch // vs, vs)
    return (canvas.transpose(2, 0, 1).astype(np.float32), heat, size, offset, mask, np.bool_(negative),
            np.bool_(plate_valid), *car)


def batches(items: list, train: bool, rng, batch_size: int):
    """Lotes de (imagen, heatmap, size, offset, máscara de centros, es negativo, matrículas válidas, y los 4 mapas
    de los vehículos). Al entrenar, en otro orden cada vez; al validar, en el orden de `items`."""
    order = rng.permutation(len(items)) if train else np.arange(len(items))
    for i in range(0, len(order), batch_size):
        parts = [sample(*items[j], train, rng) for j in order[i:i + batch_size]]
        yield [torch.from_numpy(np.stack(p)) for p in zip(*parts)]


# --- Entrenamiento ---

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--epochs", type=int, default=config.PLATE_CNN_EPOCHS)
    parser.add_argument("--limit", type=int, default=0, help="solo N imágenes (para probar que funciona)")
    parser.add_argument("--out", type=Path, default=config.PLATE_CNN_PT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="seguir desde models/plate_cnn_last.pt")
    parser.add_argument("--init", type=Path, help="empezar con los pesos de esta red (los que encajen)")
    parser.add_argument("--no-vehicles", action="store_true", help="solo matrículas (la red v2)")
    args = parser.parse_args()
    last_path = args.out.with_name(args.out.stem + "_last.pt")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(config.PLATE_CNN_THREADS)

    items = plate_items("train")
    negatives = negative_items("train")
    cars = [] if args.no_vehicles else coco_vehicle_items("train")
    if args.limit:
        items, negatives, cars = items[:args.limit], negatives[:args.limit], cars[:args.limit]
    n_val = max(1, int(len(items) * config.PLATE_CNN_VAL_FRACTION))
    perm = rng.permutation(len(items))
    val = [items[i] for i in perm[:n_val]]
    train = [items[i] for i in perm[n_val:]]
    # Los negativos también se separan: los de validación, siempre los mismos; los de entrenamiento, una parte
    # distinta en cada época (PLATE_CNN_NEG_RATIO por cada foto con matrículas).
    n_val_neg = int(len(negatives) * config.PLATE_CNN_VAL_FRACTION)
    perm = rng.permutation(len(negatives))
    val_neg = [negatives[i] for i in perm[:n_val_neg]]
    neg_pool = [negatives[i] for i in perm[n_val_neg:]]
    n_neg = round(len(train) * config.PLATE_CNN_NEG_RATIO) if neg_pool else 0
    # Y las fotos de COCO con vehículos: unas fijas para validar, y VEHICLE_COCO_PER_EPOCH distintas por época.
    n_val_cars = int(len(cars) * config.PLATE_CNN_VAL_FRACTION)
    perm = rng.permutation(len(cars))
    val_cars = [cars[i] for i in perm[:n_val_cars]]
    car_pool = [cars[i] for i in perm[n_val_cars:]]
    n_cars = min(len(car_pool), config.VEHICLE_COCO_PER_EPOCH)
    if not negatives:
        print(f"⚠ Sin negativos ({config.COCO_NEG_DIR}): la red dará falsos positivos con texto y teclados. "
              "Ver lab/train/prepare_coco_negatives.py.")
    # Validación con matrículas y negativos mezclados en lotes (orden fijo), como al entrenar.
    val = val + val_neg + val_cars
    val = [val[i] for i in rng.permutation(len(val))]
    print(f"{len(train)} imágenes con matrículas + {n_neg} negativos + {n_cars} con vehículos de COCO por época · "
          f"validación: {len(val) - len(val_neg) - len(val_cars)} + {len(val_neg)} negativos + {len(val_cars)} · "
          f"{torch.get_num_threads()} hilos")

    model = PlateNet(pretrained=True, vehicles=not args.no_vehicles)
    if args.init:
        state = torch.load(args.init, map_location="cpu", weights_only=False)["state_dict"]
        missing, _ = model.load_state_dict(state, strict=False)
        print(f"pesos de {args.init} · sin ellos (se entrenan de cero): {sorted({k.split('.')[0] for k in missing})}")
    if config.PLATE_CNN_FREEZE_S8:
        for p in model.s8.parameters():
            p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config.PLATE_CNN_LR,
                            weight_decay=1e-4)
    steps = args.epochs * -(-(len(train) + n_neg + n_cars) // config.PLATE_CNN_BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=config.PLATE_CNN_LR, total_steps=steps, pct_start=0.1)

    best = float("inf")
    first_epoch = 1
    if args.resume:
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        best, first_epoch = state["best"], state["epoch"] + 1
        print(f"siguiendo desde la época {state['epoch']} (mejor validación hasta ahora: {best:.3f})")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(first_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total = 0.0
        epoch_items = train + pick_negatives(neg_pool, n_neg, rng) + pick_negatives(car_pool, n_cars, rng)
        for img, heat, size, offset, mask, _, valid, *car in batches(epoch_items, True, rng, config.PLATE_CNN_BATCH):
            loss = loss_fn(model(img), heat, size, offset, mask, valid, car)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(img)
        model.eval()
        val_total = 0.0
        val_fp = 0                     # negativos de validación con algún pico ≥ PLATE_CNN_THRESHOLD
        with torch.no_grad():
            for img, heat, size, offset, mask, negative, valid, *car in batches(val, False, rng, config.PLATE_CNN_BATCH):
                out = model(img)
                val_total += loss_fn(out, heat, size, offset, mask, valid, car).item() * len(img)
                val_fp += int((out[0].amax(dim=(1, 2, 3))[negative] >= config.PLATE_CNN_THRESHOLD).sum())
        train_loss, val_loss = total / len(epoch_items), val_total / len(val)
        mark = ""
        if val_loss < best:
            best = val_loss
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_loss": val_loss,
                        "vehicles": model.vehicles}, args.out)
            mark = "  ← mejor, guardado"
        # Estado completo, para poder seguir si se interrumpe (--resume).
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "epoch": epoch, "best": best}, last_path)
        fp = f", {val_fp}/{len(val_neg)} negativos con pico ≥ {config.PLATE_CNN_THRESHOLD}" if val_neg else ""
        print(f"época {epoch:2d}: pérdida {train_loss:.3f} (validación {val_loss:.3f}{fp}) · "
              f"{time.perf_counter() - t0:.0f} s{mark}", flush=True)
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
