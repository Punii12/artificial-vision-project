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

# --- Detección de caras (YuNet) ---
DETECT_LONG_SIDE = 640                       # lado largo de la imagen que ve el detector (640 = sin reducir)
DETECT_LONG_SIDE_OPTIONS = (240, 320, 480, 640)
YUNET_SCORE_THRESHOLD = 0.5                  # bajo a propósito: el recall manda (principio 2)
YUNET_NMS_THRESHOLD = 0.3
YUNET_TOP_K = 5000

# --- Anonimización ---
ANON_MARGIN = 0.15                           # cada lado crece esta fracción del tamaño de la caja (1,3×)
PIXELATE_BLOCKS = 8                          # bloques en el lado largo (pocos → irreversible, principio 5)
PIXELATE_MIN_BLOCK_PX = 8.0                  # pero ningún bloque por debajo de esto (caras lejanas: menos bloques)
