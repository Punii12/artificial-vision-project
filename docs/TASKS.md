# Plan de trabajo

Plan derivado de `CLAUDE.md` §8, desglosado en tareas con un criterio de "hecho". La especificación está en `CLAUDE.md` y los detalles de diseño en `docs/ARCHITECTURE.md`.

Marca las tareas con `[x]` al acabarlas. Si al probar algo descubres un comportamiento que conviene recordar (por ejemplo, "YuNet no detecta con mascarilla"), apúntalo debajo de la tarea.

Leyenda: **[and]** Android · **[lab]** Python · **[datos]** grabar u obtener datos · ⛔ Dn = bloqueada por una decisión de §0.

---

## 0. Decisiones pendientes

**D1. Descargar YuNet** · bloquea el H1
`face_detection_yunet_2023mar.onnx`, del repositorio opencv_zoo de GitHub: unos 230 KB y licencia MIT.
→ Propuesta: descargarlo y subirlo a git en `android/app/src/main/assets/`. No contiene datos personales.

**D2. Datos para entrenar el HOG+SVM de caras** · bloquea el H4b
- Positivas: recortes de WIDER FACE (train) o de LFW.
- Negativas: parches de fondo de WIDER FACE fuera de las cajas.
Se decide al llegar al H4b.

**D3. Datos de matrículas** · bloquea el H5
Fotos propias de coches aparcados, o un dataset público. Las matrículas son datos personales, así que solo pueden ir en `data/`.

**D4. ¿Gesto y lista blanca?** · H6 y H7
Decidir más adelante si se hacen o se descartan.

---

## Hito 0 — Entorno y esqueleto

Notas de este PC:
- Hay **dos** Android Studio:
	- `C:\Program Files\Android\Android Studio` es la versión 2021.2: demasiado antigua.
	- `%LOCALAPPDATA%\Programs\Android Studio` es la 2026.2: **usar esta**.
- `JAVA_HOME` apunta a un JDK 8, que no sirve para Gradle. Para `gradlew` desde la terminal se usa el JDK que trae Android Studio (`%LOCALAPPDATA%\Programs\Android Studio\jbr`) solo para ese comando, sin cambiar nada del sistema.
- El SDK está en `%LOCALAPPDATA%\Android\Sdk`.
- Python 3.13.5 (`C:\Python313`). Le faltan `opencv-python` y `pytest`.

**[repo]**
- [ ] `.gitignore` con `data/`, `models/`, `assets/models/`, vídeos, `.venv/`, `__pycache__/` y lo de Android (`build/`, `.gradle/`, `local.properties`, `.idea/`, `*.apk`).
- [ ] `nbstripout --install`.

**[and]**
- [ ] Proyecto en `android/` con la plantilla "Empty Views Activity": Kotlin, Gradle con KTS, paquete `dev.outis`, nombre de la app **Outis**, minSdk 26 y targetSdk/compileSdk = el SDK estable más alto instalado.
- [ ] Dependencias: CameraX (`camera-core`, `camera-camera2`, `camera-lifecycle`), OpenCV desde Maven Central (≥ 4.10) y ViewBinding. Solo la ABI `arm64-v8a`.
- [ ] `OpenCVLoader.initLocal()` al arrancar, mostrando la versión de OpenCV en pantalla.
- [ ] Orientación fija en vertical.
- [ ] *Hecho:* `gradlew assembleDebug` compila desde la terminal, y la app se instala en el POCO (desde Android Studio o con `adb`) y muestra "OpenCV x.y cargado".

**[lab]**
- [ ] `.venv` con Python 3.13 y `lab/requirements.txt` (numpy, opencv-python, scikit-image, scikit-learn, matplotlib, pytest, jupyter, nbstripout).
- [ ] `lab/anon/` se puede importar desde los tests. `lab/anon/config.py` creado (vacío por ahora).
- [ ] *Hecho:* `pytest` se ejecuta sin errores.

---

## Hito 1 — Detección de caras con YuNet + pixelado ⛔ D1

**[lab] Prueba en el PC** (opcional, pero recomendado como primer paso: se itera en segundos)
- [ ] `lab/explore/yunet_webcam.py`: YuNet con la webcam o con un vídeo, más el pixelado. Con teclas para cambiar el umbral de puntuación y la resolución de detección. Sirve para ver dónde falla YuNet antes de tocar Android.
- [ ] `lab/anon/pixelate.py` en NumPy.
	- *Tests:* el valor es constante dentro de cada bloque, la media se conserva y las cajas que se salen de la imagen se recortan.

**[and]**
- [ ] `camera/`:
	- `ImageAnalysis` a 640×480 con `KEEP_ONLY_LATEST`;
	- permiso de cámara;
	- `FrameConverter` (YUV → RGBA, respetando `rowStride`/`pixelStride`, con rotación y espejo);
	- botón para cambiar entre la cámara frontal y la trasera.
- [ ] `render/SurfaceRenderer`: pinta solo los fotogramas procesados. Si hay una excepción, no pinta nada.
- [ ] `detect/YuNetFaceDetector`:
	- copia el ONNX a `filesDir`;
	- `setInputSize` con la resolución de detección;
	- convierte la salida N×15 a `Detection`.
- [ ] `anonymize/Pixelator`: `INTER_AREA` + `INTER_NEAREST`, con margen y recorte a los bordes.
- [ ] `Pipeline.kt`: RGBA → reducir → BGR → detectar → reescalar cajas → pixelar.
- [ ] `render/DebugOverlay`: fps y ms por etapa, más un control de depuración para el umbral de puntuación y la resolución de detección.
- [ ] *Tests JUnit (Kotlin puro):* escalado de cajas, margen, recorte a los bordes, espejado de coordenadas.
- [ ] *Hecho:* en el POCO, con las dos cámaras, todas las caras salen pixeladas en todos los fotogramas que se muestran, a ≥ 30 fps (o lo que se consiga, anotado aquí).

---

## Hito 2 — Tracker v1 (persistencia fail-closed)

**[and]**
- [ ] `track/` en Kotlin puro:
	- `Box` e `IoU`;
	- asociación greedy por IoU;
	- `Track` con id, caja, edad y fallos seguidos;
	- `MAX_AGE` con un margen que crece en cada fotograma;
	- la regla de qué se tapa (ARCHITECTURE §2).
- [ ] Integrarlo en `Pipeline`. En el overlay de depuración, mostrar los ids de los tracks y los que están perdidos.
- [ ] *Tests JUnit con secuencias sintéticas:*
	- si la detección desaparece k fotogramas, la cara sigue tapada y con un margen creciente;
	- una detección nueva se tapa en su mismo fotograma;
	- pasado `MAX_AGE`, el track se borra;
	- dos tracks que se cruzan.
- [ ] *Hecho:* girando la cabeza o pasando la mano por delante, la cara no parpadea sin tapar.

---

## Hito 3 — Grabación del resultado

**[and]**
- [ ] `record/Recorder`:
	- `MediaRecorder` con `VideoSource.SURFACE`, en MP4 H.264, al tamaño del fotograma procesado;
	- se pinta en su Surface el mismo bitmap que va a la pantalla;
	- el vídeo se guarda en `MediaStore` (Movies/Outis);
	- sin audio.
- [ ] Botón de grabar y parar, con un indicador.
- [ ] *Hecho:* se graba un vídeo, se ve en la galería y en ningún fotograma aparece una cara sin pixelar.

---

## Hito 4 — Miniproyectos clásicos de caras

Cada uno es independiente. El orden sugerido es el de la lista.

**4a. Viola-Jones**
- [ ] [lab, opcional] Imagen integral y evaluación de características Haar en NumPy, como ejercicio, comparada con OpenCV.
- [ ] [and] `HaarFaceDetector`: cascada frontal + perfil + perfil espejado, con NMS.
- [ ] [and] Interruptor YuNet / clásico en la interfaz, con el aviso "modo clásico (demo)".

**4b. HOG+SVM propio** ⛔ D2
- [ ] [lab] `hog.py` en NumPy:
	- gradiente [−1, 0, 1], sin signo, 9 bins;
	- interpolación trilineal;
	- celdas de 8×8, bloques de 2×2 con paso 8;
	- ventana gaussiana y L2-Hys (0,2).
- [ ] [lab] Test de equivalencia con `cv2.HOGDescriptor((64,64),(16,16),(8,8),(8,8),9)`. Si no cuadra, plan B (ARCHITECTURE R6).
- [ ] [lab] `train_face_svm.py`: `LinearSVC` con *hard negative mining*. Exportar a `face_hog_svm.json`, con el test de que la puntuación coincide.
- [ ] [and] `HogFaceDetector` (`setSVMDetector`) y `ClassicFaceDetector` = Haar ∪ HOG + NMS.

**4c. NCC → tracker v2**
- [ ] [lab] `ncc.py` en NumPy. *Test:* frente a `cv2.matchTemplate`, diferencia < 1e-4.
- [ ] [and] `NccRelocalizer`: cuando el detector no encuentra un track, se busca por NCC en una ventana de 2× y se acepta si NCC ≥ 0,5.

**4d. ORB + RANSAC → tracker v3**
- [ ] [lab] `orb_homography.py`:
	- ORB con una máscara que excluye las cajas;
	- *ratio test*;
	- `findHomography` con RANSAC;
	- con pocos inliers, se usa la identidad.
	- *Test* con una H conocida.
- [ ] [and] `CameraMotion`: predecir el centro de cada track con H_t antes del NCC.

---

## Hito 5 — Matrículas ⛔ D3

- [ ] [lab] Candidatas:
	- Sobel en x, Otsu y cierre morfológico, en NumPy y verificados con cv2;
	- contornos filtrados por relación de aspecto (3–6:1) y por área.
- [ ] [lab] Comprobar cuántas matrículas salen como candidatas, y si basta con 320×240.
- [ ] [lab] HOG+SVM con ventana de 112×24, entrenamiento y exportación.
- [ ] [and] `PlateDetector` cada M = 5 fotogramas. Los tracks de matrícula nunca pasan a `VISIBLE`.

---

## Hito 6 — (Opcional) Gesto de consentimiento ⛔ D4

- [ ] MediaPipe Gesture Recognizer (`Open_Palm`).
- [ ] Palma ≥ 3 s cerca de la cara (a su lado o por encima), y cara de frente según los puntos de YuNet.
- [ ] Si hay ambigüedad (dos caras cerca de la palma), no hay consentimiento.
- [ ] El consentimiento va ligado al track. Mensaje "consentimiento registrado".

## Hito 7 — (Opcional) Lista blanca con SFace ⛔ D4

- [ ] `FaceRecognizerSF` con `alignCrop`, usando los puntos de YuNet.
- [ ] Pantalla de alta con consentimiento explícito, almacenamiento interno y opción de borrar a una persona.
- [ ] Umbral para un FAR muy bajo, histéresis 4/6, y vuelta a `ANON` si se solapa con otro track.

## Hito 8 — (Opcional) Medición de fugas

- [ ] Grabar vídeos de prueba y anotarlos (`lab/eval/annotate.py`: fotogramas clave e interpolación).
- [ ] Modo "procesar vídeo" en la app, que vuelca a JSON las cajas tapadas en cada fotograma.
- [ ] `lab/eval/leak_rate.py`: comparar el modo clásico con YuNet, y el tracker v1 con v2 y v3.
