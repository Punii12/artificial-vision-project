# Plan de trabajo

Plan derivado de `CLAUDE.md` §8, desglosado en tareas con un criterio de "hecho". La especificación está en `CLAUDE.md` y los detalles de diseño en `docs/ARCHITECTURE.md`.

Marca las tareas con `[x]` al acabarlas. Si al probar algo descubres un comportamiento que conviene recordar (por ejemplo, "YuNet no detecta con mascarilla"), apúntalo debajo de la tarea.

Leyenda: **[and]** Android · **[lab]** Python · **[datos]** grabar u obtener datos · ⛔ Dn = bloqueada por una decisión de §0.

---

## 0. Decisiones pendientes

**D1. Descargar YuNet** · ✅ resuelta
`face_detection_yunet_2023mar.onnx`, descargado de opencv_zoo:
- 232 589 bytes; sha256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`;
- guardado como `android/app/src/main/assets/yunet.onnx`, junto a su licencia MIT (`yunet_LICENSE.txt`).

**D2. Datos para entrenar el HOG+SVM de caras** · bloquea el H4b
- Positivas: recortes de WIDER FACE (train) o de LFW.
- Negativas: parches de fondo de WIDER FACE fuera de las cajas.
Se decide al llegar al H4b.

**D3. Datos de matrículas** · bloquea el H5
Fotos propias de coches aparcados, o un dataset público. Las matrículas son datos personales, así que solo pueden ir en `data/`.

**D4. ¿Gesto y lista blanca?** · H6 y H7
Decidir más adelante si se hacen o se descartan.

---

## Mejoras pendientes (sin hito)

Cosas vistas al probar en el POCO que conviene mejorar más adelante. No bloquean ningún hito.

- [ ] **Máscaras fantasma del tracker** (anotado el 2026-12-02). Afecta al tracker en general (v1), no solo al v3.
	- **Síntoma:** YuNet pierde una cara un fotograma y la vuelve a detectar, pero queda además otra máscara durante `TRACK_MAX_AGE` (5) fotogramas.
	- **Por qué:** la detección que vuelve no casa con su track perdido, porque su IoU con la posición predicha es menor que `TRACK_IOU_MIN` (0,3). Se abre un track nuevo, y el viejo sigue tapando hasta caducar.
		- Pasa más cuando la predicción se descoloca: cara rápida, v3 con una homografía ruidosa.
		- Con una cara grande, dos máscaras así pueden tapar casi toda la pantalla.
	- **Ideas:**
		- volver a asociar con más tolerancia los tracks perdidos: un IoU menor (≈ 0,1), que el centro de la detección caiga dentro de la caja predicha, o la distancia entre centros relativa al tamaño;
		- o, al abrir un track nuevo, absorber el track perdido más cercano que se solape con él.
	- **Cuidado (principios 1 y 2):** con dos personas muy juntas, asociar de más puede quitar antes de tiempo, hasta 5 fotogramas, la máscara de una cara que YuNet no ve. Hay que decidir la regla antes de implementarla y cubrirla con tests de dos caras que se cruzan, como el que ya existe en `TrackerTest`.
- [ ] **Volver a probar el tracker v3 (movimiento de cámara)** en escenas donde domine el fondo, por ejemplo grabando una calle mientras se anda. Puede mejorar al v1; con la cara cerca no se pudo valorar (4d). Sigue apagado por defecto hasta entonces.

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
- [x] `.gitignore` con `data/`, `models/`, `assets/models/`, vídeos, `.venv/`, `__pycache__/` y lo de Android (`build/`, `.gradle/`, `local.properties`, `.idea/`, `*.apk`).
- [x] `nbstripout --install`. Es configuración local del clon (`.git/config`), así que hay que repetirlo si se clona el repo en otro PC.

**[and]**
- [x] Proyecto en `android/` (escrito a mano con la misma estructura que la plantilla "Empty Views Activity"):
	- Kotlin y Gradle con KTS;
	- paquete `dev.outis` y nombre de la app **Outis**;
	- minSdk 26, compileSdk/targetSdk 37.
- [x] Versiones: AGP 9.5.2, Gradle 9.9.2 y Kotlin 2.4.21, las mismas que ya funcionan con el Android Studio 2026.2 de este PC. Con AGP 9, Kotlin va integrado y no hace falta el plugin `kotlin-android` en el módulo.
- [x] Dependencias:
	- CameraX 1.7.0 (`camera-core`, `camera-camera2`, `camera-lifecycle`);
	- **OpenCV 4.14.0** desde Maven Central;
	- `activity-ktx` 1.13.0 (`ComponentActivity`, sin AppCompat);
	- ViewBinding.
	- Solo la ABI `arm64-v8a`. La APK de depuración pesa ~31 MB.
	- *Nota:* OpenCV 4.14 y no la 5.1, porque en la 5 `CascadeClassifier` y `HOGDescriptor` salieron del módulo principal (están en contrib, `xobjdetect`).
- [x] `OpenCVLoader.initLocal()` al arrancar, mostrando la versión de OpenCV en pantalla.
- [x] Orientación fija en vertical.
- [x] Icono provisional: una "O" pixelada.
- [x] `gradlew testDebugUnitTest assembleDebug` compila desde la terminal. La primera vez tarda ~6 min (descarga de dependencias); después, ~10 s.
	- *Aviso conocido, inofensivo:* "Unable to strip … libopencv_java4.so". AGP no encuentra la versión de NDK que espera y empaqueta las librerías nativas sin recortar. Solo afecta al tamaño.
- [x] *Hecho:* la app se instala en el POCO desde Android Studio y muestra "OpenCV 4.14.0 cargado" (comprobado el 2026-11-25; tag `h0`).

**[lab]**
- [x] `.venv` con Python 3.13 y `lab/requirements.txt` (numpy, opencv-python 4.14, scikit-image, scikit-learn, matplotlib, pytest, ipykernel, nbstripout). Se usa `ipykernel` en vez de jupyter completo, porque los notebooks se abren desde VS Code.
- [x] `pyproject.toml` en la raíz con la configuración de pytest: `lab/` en el path y marcador `data`.
- [x] `lab/anon/config.py` con las rutas, incluido `YUNET_MODEL`, que apunta al mismo ONNX que usa la app.
- [x] *Hecho:* `pytest` pasa 2 tests: OpenCV de `lab/` = OpenCV de la app, y YuNet carga y no ve caras en una imagen lisa.

---

## Hito 1 — Detección de caras con YuNet + pixelado ⛔ D1

**[lab] Prueba en el PC**
- [x] `lab/explore/yunet_webcam.py`: YuNet con la webcam (`python lab/explore/yunet_webcam.py`) o con un vídeo (pasándolo como argumento), más el pixelado.
	- Teclas: `+`/`-` cambian el umbral, `d` la resolución de detección y `b` muestra las cajas, los puntos y la puntuación de cada cara, dibujados sobre la imagen ya pixelada.
	- Usa el mismo ONNX y los mismos parámetros que la app. No escribe nada a disco.
- [x] `lab/anon/boxes.py`: gemelo de `Geometry.kt`, con los mismos casos de test en los dos lados.
- [x] `lab/anon/pixelate.py`: la media por bloques hecha a mano con `np.add.reduceat`.
	- *Tests:* cada bloque queda de un solo valor; no toca nada fuera de la región; conserva la media; región de 1 píxel; y **coincide (±1) con los dos `resize` de la app** cuando el tamaño es múltiplo del número de bloques.
- [x] `config.py` con los mismos parámetros que `Config.kt`. Un test compara los dos ficheros.

**[and]**
- [x] `camera/`:
	- `ImageAnalysis` a 640×480 con `KEEP_ONLY_LATEST` y permiso de cámara;
	- botón para cambiar entre la cámara frontal y la trasera.
	- **Decisión:** CameraX entrega el fotograma ya en RGBA y derecho (`OUTPUT_IMAGE_FORMAT_RGBA_8888` + `setOutputImageRotationEnabled`), con la conversión en código nativo. `FrameConverter` solo copia el fotograma (quitando el relleno de cada fila, `copyRows`) y lo espeja con la cámara frontal.
	- Como la imagen se espeja *antes* de detectar, no hace falta espejar coordenadas.
- [x] `render/SurfaceRenderer`: pinta solo los fotogramas procesados, en una `SurfaceView` con `lockHardwareCanvas`, centrados y sin recortar. Si falla cualquier paso, el fotograma no se pinta.
- [x] `detect/YuNetFaceDetector`:
	- crea el detector con el ONNX copiado a `filesDir` (`Assets.kt`);
	- ajusta `setInputSize` a la resolución de detección;
	- convierte la salida N×15 a `Detection`. Si la salida tiene un formato inesperado, lanza una excepción y el fotograma no se pinta.
- [x] `anonymize/Pixelator`: `INTER_AREA` + `INTER_NEAREST`, escribiendo directamente sobre la región de la imagen.
- [x] `Pipeline.kt`: RGBA → reducir → BGR → detectar en **cada** fotograma → reescalar cajas → margen → pixelar.
- [x] Botón "Depuración": muestra fps y ms por etapa (`render/FrameStats`), y abre un panel con el umbral de YuNet (deslizador) y la resolución de detección (240/320/480/640).
- [x] *Tests JUnit (Kotlin puro), 14 en total:*
	- geometría: tamaño de detección, escalado, margen, redondeo hacia fuera, recorte a los bordes, número de bloques y encaje en pantalla;
	- `copyRows`: con y sin relleno, y con la última fila sin relleno.
- [x] *Hecho:* el pipeline funciona en el POCO con las dos cámaras (comprobado el 2026-11-26). Observaciones, con los valores por defecto (umbral 0,5, detección a 320 px):
	- No se han visto falsos positivos.
	- **Muchos falsos negativos con caras lejanas.**
	- **El pixelado parpadea.** En los fotogramas en que YuNet no detecta una cara, esa cara se ve: es una fuga.
	- Las dos cosas pasan al H2.

---

## Hito 2 — Tracker v1 y caras lejanas

Sale de lo observado en el H1: el pixelado parpadea y las caras lejanas casi no se detectan.

> **Tag `h2` (2026-11-26), con tareas pendientes:** el umbral (2a), la decisión sobre las caras lejanas (2a) y la prueba en el móvil del parpadeo (2b) quedan sin marcar. Se pasa al H3 igualmente; se cierran cuando se prueben en el POCO. *(Después, durante el H3, se decidió lo de las caras lejanas: ver 2a.)*

### 2a. Caras lejanas: medir primero (5 minutos en el POCO, con "Depuración")

Por qué fallan (cálculo aproximado):
- En vertical, la cámara del POCO abarca ~55° de ancho en 480 px.
- Una cara de 15 cm mide ~25 px a 3 m y ~15 px a 5 m.
- Detectando a 320 px se reduce todo a la mitad: ~12 px a 3 m, por debajo de lo que YuNet detecta bien (~20 px).

- [x] Medir los fps con la detección a 480 y a 640 px (640 = sin reducir) y elegir el valor por defecto.
	- POCO, 2026-11-26: **480 px → 30 fps; 640 px → 24 fps.**
	- Por defecto **640**: el recall manda y 24 fps es aceptable. Si las etapas siguientes (grabación, NCC, ORB) bajan de ~20 fps, se reconsidera 480.
	- A 640 ya no se hace el `resize` previo a la detección.
- [ ] Bajar el umbral (0,3–0,4) y quedarse con el más bajo que no dé falsos positivos.
	- Mejor probarlo ya con el tracker (2b): ahora un falso positivo no dura un fotograma, sino que deja un recuadro pixelado `TRACK_MAX_AGE` fotogramas (~0,2 s).
	- *Probado en el POCO (2026-11-26):* con **0,40 salen varios falsos positivos**, y las caras inclinadas siguen sin detectarse bien. Se queda en 0,5. Falta probar valores intermedios (0,45).
- [x] Si aún no basta, decidir entre (a) y (b). **Decidido (2026-11-26): ninguna de las dos.** Las dos cuestan fps, y con la grabación ya se baja a ~20. Las caras lejanas siguen costando; se acepta. Las opciones eran:
	- (a) capturar a 1280×960 y detectar a resolución completa en cada fotograma, si los fps lo aguantan;
	- (b) capturar a 1280×960 y detectar por mosaicos: la imagen entera reducida en cada fotograma, más **un** mosaico a resolución completa por fotograma, por turnos. El tracker mantiene tapadas las caras lejanas entre visita y visita. ⚠ Una cara lejana que entra en plano puede tardar hasta N fotogramas en detectarse (N = número de mosaicos). Toca el principio 2: decidirlo antes.

### 2b. Tracker v1 (persistencia fail-closed): corrige el parpadeo

**[and]**
- [x] `track/` en Kotlin puro (detalles y decisiones en ARCHITECTURE §3.5):
	- `Box.iou` en `geom/`, con su gemelo `iou` en `lab/anon/boxes.py` y los mismos casos de test;
	- asociación greedy por IoU (`greedyIouMatch`, `TRACK_IOU_MIN` = 0,3);
	- `Track` con id, caja, edad y fallos seguidos (`misses`);
	- ~~`TRACK_MAX_AGE` = 15 fotogramas, con un margen que crece `TRACK_MARGIN_GROWTH` = 0,05 por fotograma perdido~~ → de cerca acababa tapando casi toda la pantalla. Ahora es `TRACK_MAX_AGE` = 5 y el track perdido se mueve a velocidad constante, sin crecer (`TRACK_VELOCITY_SMOOTHING` = 0,5). También `ANON_MARGIN` pasa de 0,25 a 0,15 (2026-11-26);
	- `Tracker.update` devuelve directamente qué se tapa (ARCHITECTURE §2).
- [x] Integrado en `Pipeline` (etapa "trk" en el overlay). Con "Depuración", cada track se dibuja con su id sobre lo que se está tapando: verde si se ha detectado en ese fotograma y naranja si está perdido ("#3 perdido 4/5"). Se dibuja en el lienzo de la pantalla, no en el fotograma, así que no acabará en la grabación.
- [x] *Tests JUnit con secuencias sintéticas* (26 en total en la app):
	- si una cara quieta deja de detectarse k fotogramas, sigue tapada en su sitio, sin crecer y con el mismo id;
	- si una cara en movimiento deja de detectarse (dos veces), se tapa donde predice su velocidad y el recuadro no crece;
	- al volver a detectarse, conserva el id y vuelve al margen normal;
	- una detección nueva se tapa en su mismo fotograma;
	- pasado `MAX_AGE`, el track se borra;
	- una detección lejos de todo track abre uno nuevo y el viejo sigue tapado;
	- dos caras que se cruzan, con una oculta dos fotogramas: conservan su id y están tapadas en todos los fotogramas;
	- asociación: gana el IoU más alto, una detección no va a dos tracks y por debajo del umbral no se asocia.
- [ ] *Hecho:* girando la cabeza o pasando la mano por delante, la cara no parpadea sin tapar. **← lo compruebas tú.**
	- Si se queda corto (la cara se escapa del recuadro naranja antes de volver a detectarse), probar a subir `TRACK_MAX_AGE` o `TRACK_VELOCITY_SMOOTHING` (la predicción sigue antes los cambios de velocidad); si el recuadro naranja tiembla o se pasa de largo, bajar `TRACK_VELOCITY_SMOOTHING`. Anotar aquí los valores.

---

## Hito 3 — Grabación del resultado

**[and]** (detalles y decisiones en ARCHITECTURE §3.6)
- [x] `record/Recorder`:
	- `MediaRecorder` con `VideoSource.SURFACE`, en MP4 H.264, al tamaño del fotograma procesado;
	- se pinta en su Surface el mismo bitmap que va a la pantalla (`render/FrameBitmap`: un solo `Bitmap` por fotograma para los dos);
	- se pinta con EGL + GLES 2 (`record/EglFrameWriter`). *Nota (2026-11-26):* con `lockHardwareCanvas`, la app se cerraba nada más pulsar "Grabar", porque el codificador del POCO se cae cuando hwui le pide las marcas de tiempo de los fotogramas (ARCHITECTURE §3.6);
	- el vídeo se guarda en `MediaStore` (Movies/Outis), oculto con `IS_PENDING` hasta que se para;
	- sin audio;
	- `RECORD_FRAME_RATE` = 30 (orientativo) y `RECORD_BIT_RATE` = 4 Mbit/s;
	- empezar, pintar y parar se hacen en el hilo de análisis; al salir de la app se para y se guarda;
	- necesita Android 10 (en versiones anteriores no aparece el botón).
- [x] Botón "Grabar"/"Parar" y, mientras se graba, un cronómetro rojo "● REC" arriba. Ni el indicador ni el overlay de depuración acaban en el vídeo. Etapa "rec" en el overlay.
- [x] *Hecho:* se graba un vídeo, se ve en la galería y en ningún fotograma aparece una cara sin pixelar. Comprobado en el POCO el 2026-11-26, después del cambio a EGL.
	- **Grabando, los fps bajan a ~20** (antes ~24). Falta ver en el overlay cuánto se lleva la etapa "rec".
	- Sin comprobar aún: grabar con "Depuración" activado (el vídeo no debe llevar ni los recuadros ni el texto), cambiar de cámara a mitad y salir de la app grabando.
- [x] *Bug (2026-11-26): con el móvil en horizontal casi no se detectaban caras, ni siquiera cercanas.* La interfaz está fija en vertical y el fotograma también lo estaba, así que en horizontal las caras llegaban tumbadas a YuNet. Ahora el fotograma sigue la orientación física del móvil (`OrientationEventListener` → `camera/DeviceRotation`, con histéresis) y se endereza antes de detectar; la pantalla lo pinta girado al revés (ARCHITECTURE §3.1). Coste: un `Core.rotate` (~1 ms) solo en horizontal. *Tests:* 4 de `DeviceRotation` (31 en total en la app).
	- *Nota:* la primera versión cerraba la app al abrirla. `FrameConverter` creaba un `Mat()` en el constructor, y `MainActivity` lo construye antes de cargar OpenCV (`OpenCVLoader.initLocal()` en `onCreate`): `UnsatisfiedLinkError`. **Regla:** nada que se construya como campo de `MainActivity` puede crear objetos de OpenCV en su constructor.
	- [x] En horizontal (hacia los dos lados) y boca abajo, con las dos cámaras, las caras se detectan y la pantalla se ve derecha. Un vídeo grabado en horizontal sale apaisado y derecho. Con la frontal, el espejo sigue siendo izquierda ↔ derecha. Comprobado en el POCO (tag `h3`).
- [x] *Ajuste tras probarlo:* en las caras lejanas, el pixelado apenas se distinguía de la cara sin tapar (8 bloques de 3–4 px). Ahora hay un bloque mínimo, `PIXELATE_MIN_BLOCK_PX` = 8 px: una cara lejana queda con menos bloques y más gruesos (ARCHITECTURE §3.4). Está en los dos lados (`Geometry.blockCounts` y `lab/anon/boxes.py::block_counts`), con los mismos casos de test.
- *Probado y revertido (2026-11-26): detección extra para caras inclinadas.* Queda pendiente; se retomará si hace falta.
	- **Problema:** con la cabeza inclinada a ~45° o más (en un selfie de grupo, por ejemplo), YuNet no detecta la cara en el móvil y queda sin tapar.
	- **Medido en el PC** con YuNet, el mismo modelo y el umbral 0,5:
		- con la foto limpia detecta las 8 caras, incluidas dos inclinadas (0,74 y 0,88);
		- con la imagen más pequeña o desenfocada, las inclinadas son las primeras en bajar del umbral (0,37–0,49), mientras que las derechas aguantan;
		- girando la imagen 45° vuelven a 0,77–0,90.
		- En la imagen girada, una pasada a 320 px costó ~0,3 de la detección normal a 640 px; a 640 px costaría ~1,3 veces.
	- **Lo que se probó (opción C):**
		- una detección extra por fotograma con la imagen reducida a 320 px y girada ±45°, alternando el ángulo en cada fotograma;
		- una segunda instancia de YuNet;
		- las cajas vueltas al fotograma como la envolvente de la caja girada;
		- las pasadas juntadas descartando las cajas casi enteras dentro de otra (no NMS).
	- **Resultado en el POCO:** bajó a **~8 fps** (se esperaban ~21 por los tiempos del PC) y **no mejoró la detección; de hecho, empeoró**. Se revirtió entero.
	- **Si se retoma:** antes de nada, medir en el móvil cuánto cuesta cada parte (reducir, `warpAffine`, la segunda YuNet) y averiguar por qué costó tanto más de lo estimado. La opción B (los dos ángulos en cada fotograma) sería aún más cara.

---

## Hito 4 — Miniproyectos clásicos de caras

Cada uno es independiente. El orden sugerido es el de la lista.

**4a. Viola-Jones**

Cascadas: `haarcascade_frontalface_default.xml` (ventana de 24×24, 25 etapas, 2913 tocones) y `haarcascade_profileface.xml` (20×20, 26 etapas). Están copiadas de `opencv-python` (sin descargar nada) a `android/app/src/main/assets/cascades/`, y `lab/` usa esos mismos ficheros (`config.HAAR_FRONTAL`, `config.HAAR_PROFILE`). Llevan su licencia (Intel, tipo BSD) dentro del XML.

- [x] [lab] `lab/anon/haar.py`: el detector Viola-Jones entero en NumPy (sin entrenamiento; la cascada se lee del XML de OpenCV):
	- imagen integral y de cuadrados, y suma de un rectángulo con 4 accesos;
	- lectura del XML: etapas, tocones (umbral y dos hojas) y características (2–3 rectángulos con peso);
	- normalización por la σ de la ventana, rechazo temprano por etapas y pirámide de escalas;
	- `group_rectangles` (el `minNeighbors`) y el recorte al borde.
	- *Detalles de OpenCV que hubo que copiar para dar exactamente lo mismo:*
		- la pirámide reduce la imagen, no la ventana;
		- el paso es de 2 px con escala < 2;
		- si una ventana cae en la primera etapa, se salta la siguiente;
		- las ventanas con σ ≤ 10 se descartan;
		- a los umbrales de etapa se les resta 1e-5;
		- las características van en float32 y las sumas de etapa en float64;
		- **se agrupa antes de recortar al borde** (al revés sale una caja 3 px más baja).
	- *Tests* (`test_haar.py`, 15 + 1 opcional):
		- integral igual que `cv2.integral2`;
		- lectura del XML;
		- **con la cascada recortada a 5, 8 y 12 etapas sobre una textura sintética, las mismas ventanas que `cv2.CascadeClassifier`, una a una (cientos), con la misma suma de la última etapa, y las mismas agrupadas**;
		- con la cascada entera, lo mismo que OpenCV;
		- `group_rectangles` igual que `cv2.groupRectangles`.
		- El opcional compara con caras reales si hay imágenes en `data/caras/` (fuera de git).
	- Comprobado además a mano con un selfie de grupo (710×533): frontal y perfil, idénticas a OpenCV, tanto sin agrupar (261 y 31 ventanas) como agrupadas.
	- Es lento (unos 20–30 s para una foto de 710×533): sirve para aprender, no para la app.
- [x] [lab] `lab/anon/nms.py`: NMS greedy, igual que `cv2.dnn.NMSBoxes` (test con cajas aleatorias). Gemelo de `detect/Nms.kt`, con los mismos casos de test.
- [x] [and] `HaarFaceDetector`: frontal ∪ perfil ∪ perfil sobre la imagen espejada, con NMS (IoU 0,3).
	- Puntuación para el NMS: los votos de cada detección (`detectMultiScale2`).
	- Parámetros: `HAAR_SCALE_FACTOR` = 1,1, `HAAR_MIN_NEIGHBORS` = 3 y `CLASSIC_NMS_IOU` = 0,3, iguales en `config.py` (lo comprueba un test).
	- *Bug (2026-12-02): la imagen se congelaba al pasar al modo clásico.* Sin detecciones, `detectMultiScale2` deja los votos como un `MatOfInt` vacío y sin memoria (0×1, `data = null`), y `MatOfInt.toArray()` lanza `RuntimeException` en vez de devolver un array vacío. Cada fotograma sin caras se descartaba (fail-closed: no se mostraba nada sin tapar) y la pantalla se quedaba en el último pintado. Ahora, si no hay cajas, no se leen los votos. **Ojo con `MatOfX.toArray()` en resultados que pueden venir vacíos.**
- [x] [and] Botón "Detector: YuNet / clásico (Haar)" en "Depuración".
	- En modo clásico aparece arriba el aviso "Modo clásico (demo): deja escapar más caras". No acaba en el vídeo.
	- El modo clásico arranca con la detección a 320 px (`CLASSIC_DETECT_LONG_SIDE`), porque las tres cascadas a 640 px serían lentas; el botón de resolución sigue funcionando.
	- El deslizador del umbral se desactiva, porque es de YuNet.
- [x] *Hecho:* en el POCO, el modo clásico tapa caras de frente y de perfil, se ven sus fps (etapa "det"), y se nota dónde se queda corto frente a YuNet. Comprobado el 2026-12-02:
	- **~12 fps** a 320 px (YuNet a 640: ~24);
	- detecta claramente peor que YuNet;
	- sirve como demostración para comentarlo en clase.
	- *Si se quiere más rendimiento (no hecho):*
		- `minSize` (~36 px a 320) para saltarse las escalas pequeñas, que son las que más cuestan: ~2× en "det";
		- `scaleFactor` 1,2: ~1,7×;
		- las tres cascadas en hilos paralelos;
		- cascadas LBP (hay que descargarlas);
		- quitar o alternar el perfil, o buscar solo alrededor de los tracks. Estas dos últimas tocan el principio 2, así que hay que decidirlas antes.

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
- [x] [lab] `lab/anon/ncc.py`: `ncc_map` (como `matchTemplate` con `TM_CCOEFF_NORMED`) y `best_match`, en NumPy.
	- El numerador es la correlación con la plantilla centrada.
	- El denominador sale de las imágenes integrales del Viola-Jones (`haar.integral_images`).
	- *Tests* (`test_ncc.py`, 8):
		- frente a `cv2.matchTemplate`, diferencia < 1e-4 con plantillas de 8×8 a 40×32;
		- encuentra un trozo de la propia imagen con NCC = 1;
		- no cambia si cambian el brillo y el contraste;
		- sigue a la plantilla cuando la imagen se desplaza;
		- con una ventana lisa da 0, como OpenCV.
	- *Descubierto al probar:* **con una plantilla lisa, OpenCV devuelve 1 en todas partes** (un caso especial de `templmatch.cpp`). Se copia en `ncc.py`, y la app no guarda plantillas lisas: encajarían en cualquier sitio.
- [x] [and] Tracker v2 (detalles en ARCHITECTURE §3.5b):
	- `Tracker.update(detecciones, relocalizer)` en Kotlin puro, con la interfaz `Relocalizer`, y `NccRelocalizer` con OpenCV (`matchTemplate` en gris a 320 px).
	- Ventana de 2× alrededor de la predicción (`nccSearchRect`) y NCC ≥ 0,5.
	- La NCC mantiene vivo el track hasta `TRACK_NCC_MAX_AGE` = 24 fotogramas (~1 s) sin YuNet (decidido contigo); si deja de encontrarlo, se borra a los 5, como en el v1.
	- Plantillas: solo de detecciones de YuNet, cada 5 fotogramas, en memoria; ni lisas ni de menos de 12 px.
	- Si la NCC cae sobre una cara que YuNet sí detecta en ese fotograma, se descarta (sería otra persona).
	- Botón "Tracker: v2 (NCC) / v1 (sin NCC)" en "Depuración", para comparar. En el overlay, los tracks encontrados por NCC salen en cian.
	- *Tests JUnit:* 5 del tracker v2 con un `Relocalizer` falso (44 en total en la app):
		- sigue a la cara más allá de `maxAge` y se borra al pasar `nccMaxAge`;
		- sin NCC se borra a los `maxAge`;
		- no roba la cara de otra persona;
		- al volver a detectarla, los contadores vuelven a cero;
		- busca alrededor de la predicción.
	- Y 3 de `nccSearchRect`.
- [x] *Hecho (probado en el POCO el 2026-12-02): no convence, así que queda **apagado por defecto** (`TRACK_USE_NCC` = false).*
	- Al hacer desaparecer la cara, la máscara de la NCC se iba detrás de otros objetos. La NCC siempre encuentra un máximo en la ventana y no sabe qué es una cara; con 0,5, un trozo de fondo con textura lo supera.
	- Sigue en el código y se puede encender con "Tracker" en "Depuración", para enseñar en clase cómo falla.
	- Si se retoma, las mejoras serían:
		- umbral de 0,7–0,8;
		- menos vida (~8 fotogramas);
		- exigir que el máximo destaque sobre el segundo mejor.
	- *Usos de la NCC que encajan mejor*, porque su error solo tapa de más o lo revisa una persona:
		- vigilar los tracks en `VISIBLE` (H6/H7): si su aspecto cambia de golpe, el tracker ha saltado de persona y se vuelve a `ANON`;
		- seguir matrículas entre detecciones (H5), que son rígidas, planas y con textura;
		- propagar cajas en la herramienta de anotación (H8).
	- **No** sirve para la lista blanca: mide parecido de píxeles, no identidad, y un error destaparía a un desconocido (principio 7).

**4d. ORB + RANSAC → tracker v3**
- [x] [lab] `lab/anon/orb_homography.py`. ORB, emparejamiento y `findHomography`/RANSAC son de OpenCV (CLAUDE.md §9); lo propio es:
	- `box_mask`: puntos solo fuera de las cajas ampliadas;
	- `ratio_test`: el de Lowe;
	- `is_plausible`: descarta espejos, zooms de más del 30 % y mucha perspectiva;
	- `apply_homography`, en coordenadas homogéneas;
	- volver a la identidad con pocos inliers.
	- *Tests* (`test_orb_homography.py`, 12):
		- **recupera homografías conocidas** (desplazamiento; giro y zoom; perspectiva) con menos de 1 px de error en una rejilla de puntos;
		- con imágenes sin relación, o lisas, devuelve la identidad;
		- **una "persona" que se mueve por su cuenta no falsea el movimiento si se excluye su caja**;
		- `apply_homography` igual que `cv2.perspectiveTransform`, más un caso compartido con la app.
- [x] [and] Tracker v3 (detalles en ARCHITECTURE §3.5c):
	- `geom/Homography` (Kotlin puro): aplicar H, mover una caja por su centro, pasar H de la imagen reducida al fotograma (S⁻¹·H·S) y `isPlausible`.
	- `track/CameraMotion` (OpenCV), en gris a 320 px:
		- ORB (500 puntos) fuera de las caras, que son las detecciones y los tracks, ampliadas un 50 %;
		- emparejamiento Hamming con ratio test de 0,75;
		- `findHomography` con RANSAC (3 px);
		- la identidad si hay menos de 15 inliers, si la H no es plausible o si es el primer fotograma tras girar el móvil o cambiar de cámara.
	- `Tracker.update(detecciones, cameraMotion, relocalizer)`: antes de predecir, la última medida de cada track se mueve con H_t. La velocidad pasa a ser solo la de la cara, y la predicción suma cámara + cara.
	- **Apagado por defecto** (`TRACK_USE_CAMERA_MOTION`) hasta probarlo: botón "Movimiento de cámara (v3)" en "Depuración". En el overlay, la etapa "cam" (ms) y la línea "cámara: N inliers".
	- El botón de la NCC pasa a llamarse "NCC (tracker v2): sí/no": las dos opciones son independientes.
	- *Tests JUnit:* 5 de `Homography` y 2 del tracker (51 en total en la app):
		- si la cámara gira, la cara perdida se tapa donde la lleva la cámara, y el v1 se queda atrás;
		- con la cámara compensada, la velocidad es solo la de la cara.
- [x] *Hecho (probado en el POCO el 2026-12-02): resultado no concluyente; se queda **apagado por defecto**.*
	- Solo se pudo probar con la propia cara cerca de la cámara y moviendo el móvil.
	- **Lo que se vio:**
		- mucho ruido;
		- a veces toda la pantalla tapada;
		- mal con movimientos bruscos;
		- si YuNet pierde la cara un fotograma y la vuelve a ver, a veces queda otra máscara 5 fotogramas.
	- **Por qué, probablemente:**
		- con la cara cerca, casi toda la imagen es cara (excluida y ampliada un 50 %) o cuerpo, que se mueve con la persona, y queda muy poco fondo de donde sacar puntos;
		- con movimientos bruscos, el desenfoque estropea ORB.
		- La H sale ruidosa y descoloca la predicción. Entonces la detección siguiente no casa con el track (IoU < 0,3): se abre uno nuevo, y el viejo queda 5 fotogramas como máscara fantasma. Con una cara grande, dos máscaras así tapan casi toda la pantalla.
	- El v3 está pensado para escenas donde domina el fondo, como grabar una calle andando, y eso no se ha podido probar. Sigue disponible en "Depuración".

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
