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
NANODET_MODEL = ASSETS_DIR / "nanodet.onnx"   # vehículos (opencv_zoo, Apache 2.0); el mismo que la app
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

# --- Datos de matrículas: UC3M-LP (D3), versión compacta generada con lab/train/prepare_uc3m_lp.py ---
UC3M_LP_DIR = DATA_DIR / "uc3m-lp"           # imágenes reducidas + annotations.json + recortes (fuera de git)
UC3M_LP_LONG_SIDE = 1280                     # lado largo de las imágenes que se guardan
PLATE_WIN_W = 112                            # ventana HOG de matrícula (CLAUDE.md §5.3): 4,67:1, como la UE
PLATE_WIN_H = 24

# --- Matrículas: HOG+SVM (CLAUDE.md §5.3, tema 5) ---
PLATE_MODEL = MODELS_DIR / "plate_hog_svm.json"   # lo escribe lab/train/train_plate_svm.py (fuera de git)
PLATE_NEG_PER_IMAGE = 10                     # negativos al azar por imagen de entrenamiento
PLATE_NEG_MAX_IOU = 0.3                      # un negativo no puede solaparse más que esto con una matrícula
PLATE_SVM_C = 0.01                           # regularización del SVM lineal
PLATE_MINING_ROUNDS = 2                      # rondas de hard negative mining
PLATE_MINING_PER_IMAGE = 5                   # falsos positivos que se añaden como negativos, por imagen y ronda
PLATE_HOG_SCALE = 1.05                       # pirámide de detectMultiScale
PLATE_HOG_STRIDE = 8                         # paso de la ventana (px)

# --- Matrículas: CNN propia, tipo CenterNet sobre MobileNetV3-small (H5, decidido el 2026-12-03) ---
PLATE_CNN_PT = MODELS_DIR / "plate_cnn.pt"         # pesos de PyTorch (lab/train/plate_cnn.py), fuera de git
PLATE_CNN_ONNX = MODELS_DIR / "plate_cnn.onnx"     # lo que carga la app (lab/export/export_plate_cnn.py)
PLATE_CNN_STRIDE = 8                         # paso de la rejilla de salida (px)
PLATE_CNN_FPN_CHANNELS = 64                  # canales de la pirámide de características y de las cabezas
PLATE_CNN_CROP_W = 384                       # recortes de entrenamiento (múltiplos de 32). 512×384 iba a
PLATE_CNN_CROP_H = 288                       # ~6,5 min por época en CPU; así, casi la mitad
PLATE_CNN_FREEZE_S8 = True                   # no entrenar las primeras capas (bordes y texturas): más rápido
PLATE_CNN_THREADS = 8                        # hilos de PyTorch al entrenar (todos los del PC)
PLATE_CNN_ZOOM_MIN = 0.6                     # al entrenar, cada foto se ve a un tamaño al azar respecto al
PLATE_CNN_ZOOM_MAX = 1.5                     # fotograma de la app (1 = lado largo de 640 px); al validar, a 1
PLATE_CNN_EPOCHS = 40
PLATE_CNN_BATCH = 16
PLATE_CNN_LR = 1e-3
PLATE_CNN_VAL_FRACTION = 0.1                 # parte del conjunto de entrenamiento que se aparta para validar
PLATE_CNN_INPUT_LONG_SIDE = 640              # la app le pasa el fotograma de 640×480 (múltiplo de 32)
PLATE_CNN_THRESHOLD = 0.3                    # pico mínimo del heatmap para aceptar una matrícula

# --- Matrículas dentro de vehículos (rama matriculas-coches, 2026-12-03) ---
# Medido con lab/eval/plate_cars_eval.py en UC3M-LP test y en los negativos de COCO.
NANODET_SIDE = 416                           # entrada de NanoDet (fija dentro del ONNX)
CAR_SCORE_THRESHOLD = 0.2                    # vehículos en los que se buscan matrículas (98 % las contiene)
CAR_NMS_IOU = 0.5
PLATE_CROP_MARGIN = 0.1                      # el recorte del vehículo se amplía esto por lado
PLATE_CROP_UPSCALE = 1.5                     # y se amplía ×1,5 (las matrículas lejanas pasan de 83 % a 94 %)
PLATE_CROP_MAX_SIDE = 384                    # sin pasar de este lado largo (640 → 384: recortes 60 → 36 ms, −0,5 %)
PLATE_CROP_MIN_SIDE = 16                     # vehículos más pequeños: su matrícula no se lee
PLATE_FULL_LONG_SIDE = 320                   # además, la imagen entera a 320 px…
PLATE_FULL_THRESHOLD = 0.5                   # …aceptando solo lo muy seguro: coches tan cerca que NanoDet no ve
PLATE_MERGE_NMS_IOU = 0.3                    # una misma matrícula hallada en el recorte y en la imagen entera
PLATE_IN_CAR_FRACTION = 0.9                  # una matrícula "está en" un vehículo si el 90 % de ella cae dentro
CAR_ZONE_THRESHOLD = 0.3                     # zona probable (fail-closed) solo en vehículos seguros…
CAR_ZONE_MIN_WIDTH = 200                     # …y cercanos (px de ancho a 640), si no se les ha hallado matrícula
PLATE_ZONE_X0 = 0.05                         # la zona, relativa a la caja del vehículo: donde caen el 90 % de
PLATE_ZONE_Y0 = 0.35                         # las matrículas de UC3M-LP (centro x 0,18–0,86, y 0,42–0,88)
PLATE_ZONE_X1 = 0.95
PLATE_ZONE_Y1 = 0.97

# --- Negativos de la CNN: fotos sin vehículos de COCO val2017 (lab/train/prepare_coco_negatives.py) ---
# Sin ellos, la red daba falsos positivos sin parar con texto y teclados (UC3M-LP solo tiene calles con coches).
COCO_NEG_DIR = DATA_DIR / "coco-neg"         # fotos + negatives.json (fuera de git: tienen caras reales)
COCO_NEG_TEST_FRACTION = 0.15                # parte que se aparta para medir los falsos positivos
PLATE_CNN_NEG_RATIO = 0.33                   # negativos por cada foto de UC3M-LP, en cada época (distintos)
PLATE_CNN_NEG_TEXT_WEIGHT = 3.0              # las fotos con texto probable (teclados, pantallas…) salen 3× más

# --- Matrículas: candidatas (CLAUDE.md §5.3, temas 2–4) ---
# Para imágenes de 640 px de lado largo. Ajustados con 500 imágenes de entrenamiento de UC3M-LP (H5).
PLATE_DETECT_LONG_SIDE = 640                 # lado largo de la imagen donde se buscan candidatas
PLATE_CLOSE_W = 17                           # cierre: rectángulo ancho y bajo que junta los caracteres
PLATE_CLOSE_H = 3
PLATE_OPEN_W = 9                             # apertura: rompe los puentes con la rejilla, faros, parachoques…
PLATE_OPEN_H = 5
PLATE_ASPECT_MIN = 2.0                       # ancho / alto de la caja (ver anon/plates.py)
PLATE_ASPECT_MAX = 8.0
PLATE_MIN_AREA_FRAC = 0.001                  # área de la caja, como fracción de la imagen
PLATE_MAX_AREA_FRAC = 0.1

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
