"""Exporta la CNN de matrículas (models/plate_cnn.pt) a ONNX para la app (models/plate_cnn.onnx).

La app la carga con OpenCV DNN (cv2.dnn.readNetFromONNX en lab/, Dnn.readNetFromONNX en Android), igual que
YuNet. Al exportar se comprueba que OpenCV da lo mismo que PyTorch, con el fotograma apaisado y en vertical.

Entrada "image": 1 × 3 × alto × ancho, RGB en 0–255 (float), alto y ancho múltiplos de 32.
Salidas de matrículas (rejilla de paso 8): "heatmap" 1 × 1 × h × w, "size" 1 × 2 × h × w, "offset" 1 × 2 × h × w.
Si la red tiene vehículos, además (rejilla de paso 16): "car_heatmap", "car_size" y "car_offset".
Se decodifican con anon/centernet.py::decode (en la app, detect/CenterNet.kt).

Uso, desde la raíz del repo:
    .venv/Scripts/python -I -X utf8 lab/export/export_plate_cnn.py
Después, copiar models/plate_cnn.onnx a android/app/src/main/assets/models/ (fuera de git).
"""

import argparse
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))            # anon/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))  # plate_cnn.py

from anon import config  # noqa: E402
from plate_cnn import PlateNet  # noqa: E402

PLATE_OUTPUTS = ["heatmap", "size", "offset"]
CAR_OUTPUTS = ["car_heatmap", "car_size", "car_offset"]


def outputs(model) -> list:
    return PLATE_OUTPUTS + (CAR_OUTPUTS if getattr(model, "vehicles", False) else [])
CHECK_SHAPES = [(1, 3, 480, 640), (1, 3, 640, 480)]
MAX_DIFF = 1e-4


def export(model: torch.nn.Module, path: Path) -> None:
    model.eval()
    dummy = torch.zeros(1, 3, 480, 640)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)    # el exportador clásico (TorchScript) va bien con OpenCV
        torch.onnx.export(model, (dummy,), str(path), input_names=["image"], output_names=outputs(model),
                          dynamic_axes={"image": {2: "h", 3: "w"}}, opset_version=17, dynamo=False)


def check(model: torch.nn.Module, path: Path, seed: int = 0) -> float:
    """Máxima diferencia entre PyTorch y OpenCV DNN con entradas al azar, apaisada y en vertical."""
    net = cv2.dnn.readNetFromONNX(str(path))
    gen = torch.Generator().manual_seed(seed)
    worst = 0.0
    for shape in CHECK_SHAPES:
        x = torch.rand(*shape, generator=gen) * 255
        with torch.no_grad():
            ref = [t.numpy() for t in model(x)]
        net.setInput(x.numpy())
        out = net.forward(outputs(model))
        worst = max(worst, *(float(np.abs(a - b).max()) for a, b in zip(out, ref)))
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", type=Path, default=config.PLATE_CNN_PT)
    parser.add_argument("--out", type=Path, default=config.PLATE_CNN_ONNX)
    args = parser.parse_args()
    checkpoint = torch.load(args.weights, map_location="cpu")
    model = PlateNet(pretrained=False, vehicles=checkpoint.get("vehicles", False))
    model.load_state_dict(checkpoint["state_dict"])
    export(model, args.out)
    diff = check(model, args.out)
    status = "OK" if diff < MAX_DIFF else "¡NO COINCIDEN!"
    print(f"{args.out} (época {checkpoint['epoch']}, validación {checkpoint['val_loss']:.3f}) · "
          f"OpenCV DNN vs PyTorch: máx. dif. {diff:.2e} {status}")
    if diff >= MAX_DIFF:
        sys.exit(1)


if __name__ == "__main__":
    main()
