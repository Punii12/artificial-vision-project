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
CASCADES_DIR = ASSETS_DIR / "cascades"     # cascadas Haar de OpenCV (las mismas que usa la app)
HAAR_FRONTAL = CASCADES_DIR / "haarcascade_frontalface_default.xml"
HAAR_PROFILE = CASCADES_DIR / "haarcascade_profileface.xml"

# --- Detección de caras (YuNet) ---
DETECT_LONG_SIDE = 640                       # lado largo de la imagen que ve el detector (640 = sin reducir)
DETECT_LONG_SIDE_OPTIONS = (240, 320, 480, 640)
YUNET_SCORE_THRESHOLD = 0.5                  # bajo a propósito: el recall manda (principio 2)
YUNET_NMS_THRESHOLD = 0.3
YUNET_TOP_K = 5000

# --- Modo clásico: Viola-Jones (tema 8) ---
HAAR_SCALE_FACTOR = 1.1                      # cada escala de la pirámide, 1,1 veces más pequeña
HAAR_MIN_NEIGHBORS = 3                       # detecciones solapadas que hacen falta para aceptar una cara
CLASSIC_NMS_IOU = 0.3                        # NMS sobre la unión de frontal, perfil y perfil espejado

# --- Tracker v3: movimiento de la cámara con ORB + RANSAC (tema 6) ---
MOTION_LONG_SIDE = 320                       # lado largo de la imagen en gris donde se buscan los puntos ORB
ORB_FEATURES = 500                           # puntos ORB por fotograma
MATCH_RATIO = 0.75                           # ratio test de Lowe
RANSAC_REPROJ_PX = 3.0                       # error máximo (px) de un inlier en findHomography
MOTION_MIN_INLIERS = 15                      # con menos, la cámara "no se ha movido" (identidad)
MOTION_MASK_MARGIN = 0.5                     # las cajas de las caras se amplían esto antes de excluirlas
MOTION_MAX_SCALE_CHANGE = 0.3                # |det(parte lineal) − 1| máximo entre dos fotogramas
MOTION_MAX_PERSPECTIVE = 0.002               # |h31|, |h32| máximos (en la imagen de MOTION_LONG_SIDE)

# --- Anonimización ---
ANON_MARGIN = 0.15                           # cada lado crece esta fracción del tamaño de la caja (1,3×)
PIXELATE_BLOCKS = 8                          # bloques en el lado largo (pocos → irreversible, principio 5)
PIXELATE_MIN_BLOCK_PX = 8.0                  # pero ningún bloque por debajo de esto (caras lejanas: menos bloques)
