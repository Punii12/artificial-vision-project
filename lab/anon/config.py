"""Parámetros de lab/. Es la fuente única: el resto del código no lleva números mágicos.

Los nombres van en UPPER_SNAKE_CASE. Si un parámetro también existe en la app,
se llama igual que en android/app/src/main/java/dev/outis/Config.kt.
"""

from pathlib import Path

# --- Rutas ---
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"        # vídeos e imágenes reales: fuera de git
MODELS_DIR = REPO_ROOT / "models"    # modelos entrenados por nosotros: fuera de git
ASSETS_DIR = REPO_ROOT / "android" / "app" / "src" / "main" / "assets"
YUNET_MODEL = ASSETS_DIR / "yunet.onnx"   # el mismo fichero que usa la app
