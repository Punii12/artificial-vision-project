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

**D3. Datos de matrículas** · ✅ resuelta (2026-12-03)
**UC3M-LP** (Universidad Carlos III de Madrid): 1975 fotos con 2547 matrículas españolas, anotadas (polígono y caracteres); 362 de noche.
- Licencia CC BY 4.0 ([Zenodo](https://zenodo.org/records/17152029), DOI 10.21950/OS5W4Z); hay que citar el artículo (está en el README).
- El zip (4,5 GB, fotos de 20 Mpx; MD5 `496e3b5e66b78d231f71d85c0e5e11a3`) se procesó con `lab/train/prepare_uc3m_lp.py` y se borró. Queda `data/uc3m-lp/` (378 MB, fuera de git):
	- imágenes a 1280 px;
	- `annotations.json`, con caja, polígono, tipo, luz y texto;
	- `plates_112x24.npz`, los 2547 recortes en gris.
- Para regenerarlo, se vuelve a descargar y se repite el script.
- *Ojo:* el propio dataset tapa algunos caracteres de cada matrícula con un recuadro gris liso (los `*` de `lp_id`). Puede afectar al SVM de HOG, porque los positivos tienen zonas sin bordes. Hay que medirlo al entrenar.

**D4. ¿Gesto y lista blanca?** · ✅ resuelta (2026-12-03)
Se hacen los dos, en la rama `consentimiento` (ver H6 y H7).

---

## Mejoras pendientes (sin hito)

Cosas vistas al probar en el POCO que conviene mejorar más adelante. No bloquean ningún hito.

- [x] **Ajustes de "Depuración" plegables** (2026-12-08, para la demo de la exposición). Al abrir "Depuración", los 7 ajustes, uno debajo de otro, tapaban casi toda la imagen. Ahora "Depuración" enciende las cajas y las estadísticas con los ajustes plegados en una pestaña ("▲ Ajustes"), y al desplegarlos van de dos en dos, más pequeños (`styles.xml`).
- [ ] [and] **Probar en el POCO** que la pestaña plegada no tapa la imagen y que los ajustes desplegados se leen bien.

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
- [ ] **Detectar solo en las regiones nuevas o con movimiento** (hablado el 2026-12-03). Complementa "detector cada N + flujo": en vez de esperar al siguiente fotograma clave, se detecta en el momento, pero solo donde puede haber algo nuevo.
	- Las regiones salen de tres sitios:
		1. **Lo que entra en plano:** la parte del fotograma que el anterior, movido con el movimiento de la cámara (homografía v3 o giroscopio), no cubre. Una franja en el borde hacia el que se gira.
		2. **Lo que se mueve por su cuenta:** la diferencia con el fotograma anterior *compensado* (|I_t − warp(I_t−1, H)|), y luego suavizado, Otsu, apertura y cierre, y componentes conexas. Sin compensar la cámara no sirve, porque con el móvil en la mano cambia toda la imagen.
		3. **Las caras cuyo flujo ha fallado.**
	- Se detecta solo en esas regiones (YuNet y la CNN de matrículas aceptan cualquier tamaño), más una detección completa cada N fotogramas como red de seguridad. Sin ella, una cara que aparece sin moverse (se gira hacia la cámara) no se detectaría.
	- **Dónde falla:**
		- el paralaje de los objetos cercanos deja residuo aunque no se muevan;
		- los cambios de exposición cambian toda la imagen (hay que normalizar el brillo o hacer una pasada completa);
		- si las regiones cubren media imagen (calle llena, móvil temblando), no ahorra nada y conviene la detección completa.
	- **Ventaja:** permite subir N sin que lo nuevo tarde en taparse.
	- Buen miniproyecto en `lab/` primero (junta los temas 2–6: Otsu, morfología y componentes, ya implementados para las candidatas a matrícula, y la homografía de `orb_homography.py`). Medir cuánto ahorra en vídeos reales antes de llevarlo a la app.
- [ ] **Optimización final de rendimiento** (hablado el 2026-12-03; **al final**, cuando los modelos sean los definitivos, porque si no habría que repetirla en cada reentrenamiento). Pensando también en unas gafas inteligentes, por orden de impacto:
	1. **El acelerador del chip:** en Android, OpenCV DNN corre en la CPU. Pasar YuNet y la CNN de matrículas a TFLite/LiteRT sobre la GPU o el NPU del Snapdragon (Hexagon; en gafas, por ejemplo, Snapdragon AR1) suele ir varias veces más rápido y deja la CPU libre. En `lab/`, el mismo modelo con el intérprete de Python, para comparar.
	2. **Cuantizar a int8:** opencv_zoo ya da YuNet en int8. Nuestra CNN se puede cuantizar al exportarla. Hay que medir: en algunas CPUs ARM, int8 con OpenCV no es más rápido.
	3. **Menos redes:** una sola red para caras, vehículos y matrículas, en vez de YuNet + la CNN, cada una con su pasada.
	4. **Movimiento de la cámara con la IMU** (giroscopio) en vez de ORB + RANSAC: casi gratis, y en unas gafas es el movimiento de la cabeza.
	5. **Menos píxeles:** detección a menos resolución, mosaicos por turnos (ver la opción (b) del H2) o solo en las regiones nuevas (la idea de arriba).
	6. **Hilos:** el detector de caras en un hilo aparte, como las matrículas. Y vigilar que OpenCV no reparta el trabajo entre los núcleos lentos (big.LITTLE).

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

> **Pendiente:** el tag `h4` (2026-12-02) se creó sin el 4b. `hog.py` y su test de equivalencia no necesitan datos, y se harán al llegar a la verificación de matrículas del H5, que usa el mismo HOG. El entrenamiento del SVM de caras sigue bloqueado por D2.

- [x] [lab] `hog.py` en NumPy (hecho en el H5, que usa el mismo HOG para matrículas):
	- gradiente [−1, 0, 1], sin signo, 9 bins;
	- interpolación trilineal;
	- celdas de 8×8, bloques de 2×2 con paso 8;
	- ventana gaussiana y L2-Hys (0,2).
- [x] [lab] Test de equivalencia (`test_hog.py`): con 64×64 (caras) y 112×24 (matrículas), diferencia máxima < 1e-3 frente a `cv2.HOGDescriptor`. Medido con recortes reales: 3·10⁻⁴; viene del `atan2` aproximado de OpenCV. No hace falta el plan B (R6).
	- Detalles de OpenCV que hubo que copiar:
		- la gaussiana se centra en `i − alto/2` (sin +0,5);
		- la primera normalización es 1/(‖v‖ + 0,1·36);
		- los bloques, y las celdas dentro de cada bloque, van por columnas.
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

## Hito 5 — Matrículas

- [x] [lab] Candidatas (`lab/anon/plates.py`), con las piezas a mano en NumPy e iguales que OpenCV:
	- `filters.py` (Sobel en x ≡ `cv2.Sobel` + `convertScaleAbs`);
	- `threshold.py` (Otsu ≡ `cv2.threshold` + `THRESH_OTSU`, el mismo bucle);
	- `morphology.py` (dilatación, erosión, cierre y apertura con rectángulo ≡ `cv2`);
	- `components.py` (componentes conexas por tramos con union-find ≡ `cv2.connectedComponentsWithStats`). Dan la misma caja que el rectángulo de cada contorno exterior, y se usan en lugar de trazar contornos.
	- Pipeline: Sobel x → Otsu → cierre 17×3 → **apertura 9×5** → componentes con proporción **2–8** y área entre el 0,1 % y el 10 % de la imagen.
	- *Tests* (`test_plates.py`, 32): cada pieza frente a OpenCV, y matrículas sintéticas de tres tamaños.
- [x] [lab] Medido con `lab/eval/plate_recall.py` en las 491 matrículas de test (IoU ≥ 0,5):

	| Pipeline | 640 px | 320 px |
	|---|---|---|
	| Sobel → Otsu → cierre → proporción 3–6 (el de `CLAUDE.md`) | 28 % | 17 % |
	| + apertura 9×5 y proporción 2–8 | **48 %** (5,3 candidatas/imagen, 47 ms en NumPy) | 29 % |

	- **320 px no basta.** El diagnóstico a 640 px con el primer pipeline:
		- el **55 % de las matrículas se fundían** con otros bordes (rejilla, faros, parachoques) en una mancha mucho mayor, y por eso se añade la apertura;
		- un 8 % caían por la proporción (~2,4:1, más altas de lo esperado);
		- el resto, manchas partidas o inexistentes.
	- Probado en 500 imágenes de entrenamiento:
		- **varias escalas** (320 + 640 + 960 px) llegan al **54 %**, con 15 candidatas por imagen;
		- un umbral local en vez de Otsu, ~44 %;
		- suavizar antes de Sobel empeora.
	- Con la apertura, una matrícula muy grande se parte por el hueco entre números y letras; a menor escala sale entera (test sintético). Es la misma razón por la que ayudan las varias escalas.
	- **Conclusión:** las candidatas clásicas se quedan en torno a la mitad de las matrículas. El método de manual (Sobel + Otsu + cierre) supone primeros planos de un solo coche, y UC3M-LP son escenas con varios coches y fondo.
	- **Decidido (2026-12-03), opción B:** usar el HOG+SVM como detector de ventana deslizante en toda la imagen, sin depender de las candidatas. Las candidatas quedan como ejercicio.
- [x] [lab] HOG+SVM con ventana de 112×24 (`lab/train/train_plate_svm.py`):
	- positivos: los 2056 recortes de entrenamiento;
	- negativos: 15 800 al azar, de 0,5 a 3 veces la ventana y con IoU < 0,3, más 15 800 difíciles en 2 rondas de *hard negative mining* con `cv2.HOGDescriptor` (el mismo detector que la app);
	- `LinearSVC` (C = 0,01, clases equilibradas). 11 minutos.
	- Exportado a `models/plate_hog_svm.json` con la geometría dentro. `test_plate_model.py` comprueba que la puntuación con nuestro HOG coincide con `cv2.HOGDescriptor.detect`.
	- En entrenamiento: el 92 % de los positivos y el 7,5 % de los negativos puntúan ≥ 0. Mucho fondo se parece a una matrícula.
- [x] [lab] Medido como detector de ventana deslizante (`lab/eval/plate_detect.py`) en las 491 matrículas de test. "Detectada" es IoU ≥ 0,5:

	| Modo, umbral | Ancho a 640 px: <40 · 40–60 · 60–100 · ≥100 | FP/imagen | PC |
	|---|---|---|---|
	| 640, 0 | 0 % · 0 % · 20 % · 84 % | 5 | 30 ms |
	| 640 ×2, 0 | 5 % · 62 % · 78 % · 87 % | 13,5 | 155 ms |
	| 640 ×2, 0,5 | 0 % · 28 % · 56 % · 72 % | 0,2 | 155 ms |
	| 1280, 0 | 4 % · 68 % · 78 % · 83 % | 13 | 216 ms |

	- **A 640 px, que es lo que ve el móvil, la ventana de 112 px no cabe en la mayoría de matrículas** (mediana: 55 px). Hay que ampliar ×2, a costa de unas 5 veces más tiempo.
	- **No hay un buen punto de trabajo.** Con umbral 0 se detecta el 78–87 % de las matrículas legibles (≥ 60 px), pero con 13 falsos positivos por imagen, que serían 13 recuadros pixelados de más. Con 0,5 bajan a 0,2, pero solo se detecta el 56–72 %.
	- Las de < 40 px no se detectan, pero tampoco se pueden leer.
	- *Ojo:* "tapadas" (≥ 90 % de la matrícula dentro de alguna máscara) sale alto con umbrales bajos solo porque los falsos positivos lo tapan todo. Hay que leerlo junto a los FP/imagen.
	- **Pendiente de decidir** (2026-12-03): mejorar el HOG+SVM, pasar a una CNN pequeña o replantearlo (ver el resumen de ese día).
- **Decidido (2026-12-03): CNN propia pequeña**, como prevé `CLAUDE.md` si lo clásico no basta: un CenterNet sobre MobileNetV3-small (torchvision, BSD), entrenado con UC3M-LP. El HOG+SVM y las candidatas quedan como la parte clásica, para comparar.
- [x] [lab] Piezas:
	- `anon/centernet.py`: mapas objetivo y decodificación; su gemelo en la app es `CenterNet.kt`;
	- `train/plate_cnn.py`: red y entrenamiento, con aumentos que incluyen recuadros grises para que no aprenda el tapado del dataset;
	- `export/export_plate_cnn.py`: ONNX, con la comprobación de que OpenCV DNN = PyTorch (diferencia ~1e-7, en apaisado y en vertical);
	- `eval/plate_cnn_eval.py`: las mismas métricas que el HOG+SVM.
	- *Tests:* `test_centernet.py` (6) y `test_plate_cnn.py` (6).
	- Instalado en el `.venv`: torch 2.15 y torchvision 0.29 (CPU), y `onnx`.
- [x] [and] Parte de la app, lista y compilada (54 tests):
	- `detect/CenterNet.kt` (Kotlin puro, caso compartido con `lab/`);
	- `detect/PlateDetector.kt` (OpenCV DNN);
	- en el `Pipeline`, matrículas cada `PLATE_DETECT_EVERY` = 5 fotogramas con su propio `Tracker` (`PLATE_TRACK_MAX_AGE` = 10), pixeladas como las caras;
	- en "Depuración", recuadros magenta y el botón "Matrículas: sí/no".
	- **Si falta `assets/models/plate_cnn.onnx`, la app arranca solo con caras y avisa** ("Sin modelo de matrículas").
- [x] [lab] Entrenada (`lab/train/plate_cnn.py`, 2026-12-03):
	- 40 épocas de ~80 s en el PC (8 hilos, recortes de 384×288, la primera etapa congelada). 1422 imágenes para entrenar y 158 para validar.
	- La mejor validación es la de la época 36 (pérdida 0,648), que es la que se exporta. Las últimas épocas ya no mejoraban.
	- Guarda el estado completo en cada época (`models/plate_cnn_last.pt`). Si se corta, se sigue con `--resume` y las mismas `--epochs`. Con la tapa cerrada, el portátil suspende el proceso y sigue al abrirlo; con batería, Windows lo limita a ~2 núcleos.
	- Exportada a `models/plate_cnn.onnx` (4 MB). OpenCV DNN y PyTorch difieren en 6e-6.
- [x] [lab] Medida con `lab/eval/plate_cnn_eval.py` en las mismas 491 matrículas de test que el HOG+SVM:

	| Modelo, fotograma, umbral | Detectadas (IoU ≥ 0,5), ancho a 640 px: <40 · 40–60 · 60–100 · ≥100 | Tapadas | FP/imagen | PC |
	|---|---|---|---|---|
	| HOG+SVM, 640 ×2, 0 | 5 % · 62 % · 78 % · 87 % | — | 13,5 | 155 ms |
	| HOG+SVM, 640 ×2, 0,5 | 0 % · 28 % · 56 % · 72 % | — | 0,2 | 155 ms |
	| CNN, 640, 0,2 | 89 % · 100 % · 100 % · 99 % (97 %) | 95 % | 0,36 | 29 ms |
	| **CNN, 640, 0,3** | **88 % · 100 % · 99 % · 99 % (97 %)** | **95 %** | **0,16** | 29 ms |
	| CNN, 640, 0,5 | 73 % · 91 % · 91 % · 95 % (87 %) | 86 % | 0,04 | 29 ms |
	| CNN, 480, 0,3 | 72 % · 99 % · 99 % · 99 % (92 %) | 91 % | 0,14 | 17 ms |

	- **La CNN gana en todo:** detecta casi todas las matrículas legibles (≥ 40 px), y con un falso positivo cada 6 imágenes en vez de 13 por imagen. Además, es 5 veces más rápida que el HOG+SVM a ×2.
	- **Umbral: se queda en 0,3** (`PLATE_CNN_THRESHOLD`, igual en `lab/` y en la app). Bajarlo a 0,2 no tapa más matrículas y duplica los FP; subirlo a 0,5 pierde un 10 %. Ya estaba en 0,3 antes de medir; test solo lo confirma.
	- **Lo que más cuesta son las de < 40 px** (83 % tapadas). A 480 px caen al 70 %, así que la app detecta a 640.
- [x] [and] Primera prueba en el POCO (2026-12-03):
	- **Se cerraba al arrancar:** `JNI DETECTED ERROR … can't call int java.util.ArrayList.size() on instance of java.util.Arrays$ArrayList`. El JNI de OpenCV (`Net.forward(List<Mat>, List<String>)`) exige un `java.util.ArrayList` de verdad, y el `listOf()` de Kotlin no lo es. Corregido con `arrayListOf()`. Los tests no lo pueden cazar, porque solo pasa con el OpenCV nativo del móvil.
	- **Falsos positivos sin parar:** enfocando a la pantalla del ordenador, sin ningún coche, creó 54 tracks de matrícula en 20 s. UC3M-LP solo tiene calles con coches, así que la red nunca había visto una escena sin matrículas, y el texto y los teclados se le parecen.
		- Reproducido en el PC con texto sintético: teclados, 3,9 FP/imagen con umbral 0,3; código y documentos, 0,1–0,3.
		- **Subir el umbral no sirve:** con 0,7 ya no hay FP, pero se escapa casi la mitad de las matrículas (tapadas: 55 %).
		- En fotos de COCO sin vehículos daba 0,11 FP/imagen, y 0,20 en las que tienen texto. La pantalla vista con la cámara es más difícil que eso.
- [x] [lab] **Reentrenada con negativos de COCO (v2, 2026-12-03)**, decidido con el usuario. El modelo anterior queda en `models/plate_cnn_v1.*`.
	- `lab/train/prepare_coco_negatives.py`: de COCO val2017, las fotos sin coches, motos, autobuses ni camiones, ni semáforos, señales de stop, parquímetros o bocas de riego (calles con coches sin anotar). Salen 3458 para entrenar y 610 para test, en `data/coco-neg/` (630 MB, fuera de git).
	- `plate_cnn.py`: en cada época, 469 negativos distintos, un tercio de las fotos de UC3M-LP (`PLATE_CNN_NEG_RATIO`). Los que tienen texto probable salen 3× más (`PLATE_CNN_NEG_TEXT_WEIGHT`). La validación incluye 345 negativos, y cada época dice cuántos tienen algún pico ≥ 0,3.
	- `plate_cnn_eval.py` mide además los FP/imagen en los negativos de test, en total y en los que tienen texto.
	- *Tests:* `test_plate_cnn.py` (+4) y `test_coco_negatives.py` (3).
	- 40 épocas de ~95 s (unos 65 min, enchufado). La mejor validación es la de la época 36 (0,668); en validación, solo 3 de 345 negativos tienen algún pico ≥ 0,3.
	- Medida con umbral 0,3 y fotograma de 640 px:

		| | v1 (solo UC3M-LP) | **v2 (+ COCO)** |
		|---|---|---|
		| UC3M-LP test: tapadas, ancho <40 · 40–60 · 60–100 · ≥100 | 95 % (83 · 100 · 99 · 99) | **95 % (83 · 99 · 99 · 97)** |
		| UC3M-LP test: FP/imagen (calle) | 0,16 | **0,12** |
		| COCO test sin vehículos: FP/imagen (fotos con alguno) | 0,11 (10 %) | **0,03 (3 %)** |
		| COCO test, solo las fotos con texto | 0,20 | **0,01** |
		| Teclados sintéticos (15 imágenes) | 3,9 | **0,8** |
		| Código y documentos sintéticos | 0,1–0,3 | 0–0,1 |

	- **Tapa lo mismo y da muchos menos FP fuera de la calle.** Los teclados siguen siendo lo más difícil. La época 27 daba 0,2 FP/imagen con ellos, pero con solo 15 imágenes sintéticas la diferencia es ruido. Las puntuaciones máximas con texto ya no pasan de ~0,4.
	- El umbral se queda en 0,3. Si en el móvil siguen saliendo FP con el teclado, 0,4 los quitaría, a cambio de tapar el 93 % de las matrículas en vez del 95 % (el 78 % de las de < 40 px).
	- Copiada a `assets/models/`; la APK la lleva.
- [x] [and] Probado en el POCO (2026-12-03): **seguía viendo matrículas donde no las había**, la máscara solo tapaba bien con el coche quieto, y los fps bajaban de 15. Decidido con el usuario rehacer la parte de matrículas en la rama `matriculas-coches`.

### Rama `matriculas-coches`: vehículos → matrícula, en otro hilo, con flujo óptico (2026-12-03)

Decidido con el usuario: NanoDet (opencv_zoo) para los vehículos, y zona probable solo en vehículos cercanos.

- [x] [lab] `anon/nanodet.py`: *letterbox* y decodificación de NanoDet en NumPy (GFL: distancias como distribución sobre 0…7 pasos). `nanodet.onnx` va en `assets/`, en git como YuNet, con su licencia Apache 2.0. *Tests:* `test_nanodet.py` (8, con un caso compartido con la app).
	- Su entrada es fija, 416×416 (lo pone el ONNX). Tarda 53–62 ms en el PC, unas 3,5 veces YuNet a 640 px: **no cabe en el bucle de cada fotograma**.
- [x] [lab] `anon/plate_search.py`: recortes de los vehículos, zona probable y combinación. *Tests:* `test_plate_search.py` (6, compartidos con la app).
- [x] [lab] Medido con `eval/plate_cars_eval.py` (fotograma de 640 px):

	| | UC3M-LP test: tapadas (<40 · 40–60 · 60–100 · ≥100 px) | FP/imagen en la calle | FP/imagen en COCO sin vehículos | PC |
	|---|---|---|---|---|
	| CNN v2 sola, toda la imagen | 94,7 % (83 · 99 · 99 · 97) | 0,124 | 0,026 | 37 ms |
	| **Vehículos → CNN en recortes ×1,5 (≤ 384 px) + imagen a 320 ≥ 0,5** | **97,1 % (93 · 99 · 99 · 99)** | **0,091** | **0,003** | ~108 ms |

	- **Solo dentro de vehículos:** con NanoDet ≥ 0,2, el 98 % de las matrículas caen dentro de uno (≥ 0,3: 93 %). Fallan sobre todo los coches tan cercanos que llenan la imagen.
	- **La imagen entera a 320 px, aceptando ≥ 0,5,** recupera esos coches cercanos (las ≥ 100 px, de 78 % a 99 %). El texto y los teclados no pasaban de 0,45.
	- **Recortes:** ampliados ×1,5, las matrículas < 40 px pasan de 83 % a 93 %. Con un tope de 384 px de lado, los recortes bajan de 60 a 36 ms tapando un 0,5 % menos; con 320, 31 ms y 96,7 %.
	- **Umbral de la CNN dentro de vehículos:** 0,3. Con 0,2 tapa un 0,2 % más con el doble de FP.
	- **Zona probable:** en UC3M-LP no tapa ninguna matrícula más (en fotos fijas, si el coche está cerca, su matrícula se encuentra). Sale en 0,15 vehículos por imagen (1,8 % de la imagen) y en COCO, 0,01. Su papel es el vídeo: los fotogramas en que la matrícula sale movida.
	- Dónde está la matrícula en su vehículo (UC3M-LP): centro x 0,18–0,86, y 0,42–0,88 (percentiles 5–95).
- [x] [and] App:
	- `NanoDet.kt` + `CarDetector.kt` (vehículos);
	- `PlateSearch.kt` (combinación, Kotlin puro);
	- `PlateFinder.kt` (vehículos → recortes → imagen reducida);
	- `PlateWorker.kt` (su hilo);
	- `PlateTracker.kt` (Kotlin puro) + `LkFlow.kt` (Lucas-Kanade con comprobación de ida y vuelta);
	- en el `Pipeline`, sustituyen a la CNN cada 5 fotogramas.
	- *Tests:* `NanoDetTest` (5), `PlateSearchTest` (6), `PlateTrackerTest` (10; flujos falsos: traslación, escala, flujo perdido, un punto rebelde, búsqueda atrasada…). 75 en total.
	- En "Depuración": vehículos en azul, zonas en amarillo, "sin flujo n" en las matrículas que lo pierden, y lo que tarda cada búsqueda.
- [x] [and] Primera prueba en el POCO (2026-12-03):
	- **Detecta mucho mejor.** En la habitación, sin coches, no sale ninguna matrícula, ni enfocando texto. NanoDet solo vio un "autobús" en la ventana.
	- **Los M# falsos solo salen en coches cercanos con texto.**
	- **Las zonas (Z#) molestaban mucho:** enormes, también en coches de lado, y deslizándose por la carrocería.
	- **Baja a 10–12 fps:** el hilo de búsqueda no paraba y ocupaba la CPU de las caras.
- [x] **Quitadas las zonas probables** (decidido con el usuario). En `lab/` no tapaban ninguna matrícula más. Fuera `CAR_ZONE_*`, `PLATE_ZONE_*` y `PlateKind`.
- [x] **Una búsqueda de matrículas como mucho cada `PLATE_SEARCH_EVERY` = 5 fotogramas** (decidido con el usuario: las matrículas importan menos que las caras). Si la búsqueda tarda más de 5 fotogramas, este límite no cambia nada y habrá que bajar su coste (R12).
- [x] **Umbral de la CNN dentro de vehículos: 0,3 → 0,4** (`PLATE_IN_CAR_THRESHOLD`; el de la CNN sola sigue en 0,3). Medido sin zonas y con recortes ≤ 384 px:

	| Umbral | UC3M-LP test: tapadas (<40 · 40–60 · 60–100 · ≥100 px) | FP/imagen en la calle | FP/imagen en COCO |
	|---|---|---|---|
	| 0,3 | 96,7 % (93 · 98 · 98 · 99) | 0,091 | 0,002 |
	| 0,35 | 96,3 % (91 · 98 · 98 · 99) | 0,063 | 0,002 |
	| **0,4** | **95,9 % (90 · 98 · 98 · 99)** | **0,046** | 0,002 |
	| 0,5 | 94,3 % (85 · 96 · 97 · 99) | 0,030 | 0,002 |

	- Con 0,4, la mitad de FP. Solo se pierden matrículas de < 40 px, ilegibles; con 0,5 ya se escapan legibles.
- [x] [and] Segunda prueba en el POCO (2026-12-03): "det" ~60 ms y **búsqueda 450–500 ms**, así que el límite de una búsqueda cada 5 fotogramas no llegaba a actuar. Siguen saliendo varios falsos positivos, y NanoDet ve muchos "coches" que no lo son.
- [x] **Vehículo 0,2 → 0,3, como mucho 6 recortes, y 5 fotogramas de descanso entre búsquedas** (`PLATE_SEARCH_REST`, en vez de "una cada 5").
	- Barrido en UC3M-LP test, con la matrícula a 0,4: con 0,3, FP 0,046 → 0,035 y recortes 4,9 → 2,9 por imagen, perdiendo solo < 40 px (95,9 → 94,5 %). Con 0,35 o más, se pierden legibles sin ganar FP.
	- Subir la imagen entera a 0,6 quitaba FP (0,035 → 0,020), pero dejaba escapar el 6 % de las matrículas ≥ 100 px. No se hace.
- [x] [lab] **Una sola red para vehículos y matrículas (v3)**, decidido con el usuario: NanoDet sale del móvil y se queda en `lab/` como profesor.
	- `train/prepare_coco_negatives.py` guarda también las fotos de COCO con vehículos y sus cajas: 660 para entrenar y 116 para test, en `data/coco-cars/`. Fuera las que tienen regiones "crowd".
	- `train/label_uc3m_vehicles.py`: NanoDet (≥ 0,3) etiqueta los vehículos de UC3M-LP, 6235 en 1975 fotos. Para cada matrícula que no cae dentro de ninguno, se infiere un vehículo a su alrededor (204) con las proporciones medianas: la matrícula es el 21 % del ancho y el 9 % del alto, y su centro está a media anchura y al 69 % de la altura.
	- `train/plate_cnn.py`:
		- cabeza de vehículos (heatmap, size, offset) sobre el paso 16;
		- las matrículas de COCO no cuentan, porque no están anotadas (`focal_loss` con `valid` por imagen);
		- los vehículos se recortan con el recorte de entrenamiento y cuentan si queda ≥ 30 % a la vista;
		- `--init` (parte de otra red) y `--no-vehicles` (la v2).
	- Entrenada 30 épocas desde la v2 (~2 min/época): la mejor validación es la de la época 29. Exportada con 6 salidas, y OpenCV = PyTorch (7e-6).
	- Medida con `eval/plate_cars_eval.py --single`:

		| | Tapadas (<40 · 40–60 · 60–100 · ≥100 px) | FP calle | FP COCO | Matrículas dentro de un vehículo | PC |
		|---|---|---|---|---|---|
		| NanoDet ≥ 0,3 + recortes (v2) | 94,3 % (83 · 97 · 99 · 99) | 0,035 | 0,002 | 93 % | 141 ms |
		| Una red, vehículo ≥ 0,2 | 93,7 % (81 · 99 · 97 · 99) | 0,041 | 0,003 | 96 % | 43 ms |
		| **Una red, vehículo ≥ 0,3** | **93,5 % (80 · 99 · 97 · 99)** | **0,041** | **0,003** | **92 %** | **43 ms** |
		| Una red, vehículo ≥ 0,4 | 92,3 % (77 · 98 · 97 · 97) | 0,041 | 0,002 | 85 % | 43 ms |

	- **3 veces más rápida, perdiendo 0,8 puntos en matrículas ilegibles** (las de < 40 px, que se beneficiaban de los recortes ampliados). Vehículo a 0,3: en COCO sin vehículos ve 0,3 "vehículos" falsos por foto (con 0,2, 0,9).
	- La v2 queda en `models/plate_cnn_v2.*`. `nanodet.onnx` se mueve a `lab/models/`.
	- *Tests:* `test_plate_cnn.py` (+5), `test_coco_negatives.py` (+1), `test_plate_search.py` (caso compartido de una sola red).
- [x] [and] La app pasa a la v3:
	- `PlateDetector` lee las 6 salidas y rechaza un modelo sin vehículos;
	- `PlateFinder` hace una pasada y `PlateSearch.combineSingle` combina;
	- fuera `CarDetector`, `NanoDet` y su test;
	- en `Config.kt` entran `VEHICLE_CNN_STRIDE` y `VEHICLE_HEAD_THRESHOLD` = 0,3, y salen los de NanoDet y los recortes.
	- La APK pasa de 38,9 a 35,8 MB. 68 tests.
- [x] [and] Tercera prueba en el POCO, con la v3 (2026-12-03): **búsqueda 140–165 ms** (antes 450–500), pero la app sigue a ~14 fps porque YuNet ("det") tarda ~60 ms. **Detecta peor coches y matrículas:**
	- no ve la matrícula de un coche de ~180 px de ancho, fotografiado de la pantalla del portátil;
	- las cajas de vehículo cubren solo parte del coche;
	- sale una caja de vehículo enorme y falsa (0,32).
- [x] **Recortes de los vehículos estrechos y caja ampliada para "dentro"**, con la misma red (sin reentrenar). Barrido en UC3M-LP test (vehículo 0,3, matrícula 0,4):

	| | Tapadas (<40 · 40–60 · 60–100 · ≥100 px) | FP calle | FP COCO | PC extra |
	|---|---|---|---|---|
	| v3 tal cual | 93,5 % (80 · 99 · 97 · 99) | 0,041 | 0,003 | — |
	| + caja del vehículo ampliada 20 % | 93,7 % (81 · 99 · 97 · 99) | 0,051 | 0,003 | 0 |
	| + recortes ×1,5 de vehículos < 300 px (umbral 0,4) | 96,3 % (90 · 99 · 98 · 99) | 0,071 | 0,003 | +17 ms |
	| **ídem con umbral 0,45 en los recortes** | **96,3 % (90 · 99 · 98 · 99)** | **0,063** | **0,003** | **+17 ms** |
	| + recortes de todos los vehículos | 96,5 % (90 · 99 · 99 · 99) | 0,076 | 0,003 | +31 ms |

	- Tapa más que NanoDet + recortes (94,3 %), a la mitad de coste. Los FP en coches suben de 0,041 a 0,063; fuera de los coches, igual.
	- Umbral más alto en los recortes (0,5 o más) pierde matrículas pequeñas más deprisa que FP.
	- `VEHICLE_GATE_MARGIN`, `VEHICLE_CROP_MAX_WIDTH`, `VEHICLE_CROP_MARGIN` y `VEHICLE_CROP_THRESHOLD`, en los dos lados. *Tests:* casos compartidos de `small_vehicle_crops` y de `combine_single` con recortes. 71 tests en la app.
- [ ] [and] **Probar en el POCO** la v3 con recortes (*primera impresión, 2026-12-03:* muy pocos falsos positivos y buen seguimiento de las matrículas cercanas; falta probar las lejanas): matrículas de coches pequeños o lejanos, búsqueda (estimada ~200 ms), fps; mejor con coches de verdad que con fotos en una pantalla.
- [x] **fps:** el cuello de botella ya es YuNet (~60 ms de "det"). Resuelto en la rama `caras-flujo`: caras cada 3 fotogramas + flujo óptico.
- [ ] [lab] (Opcional) Lucas-Kanade en NumPy, frente a `cv2.calcOpticalFlowPyrLK`, como miniproyecto (tema 6).

---

### Rama `caras-flujo`: detector de caras cada 3 fotogramas + flujo óptico (2026-12-03)

Decidido con el usuario (N = 3): en el POCO, YuNet a 640 px tardaba ~60 ms de los ~71 de cada fotograma (~14 fps). Cambia CLAUDE.md §5.1 ("se detecta en cada fotograma").

- [x] [and] `track/FlowBox.kt`: mover una caja con el flujo de sus puntos, sacado de `PlateTracker` para compartirlo.
- [x] [and] `track/FaceFlow.kt`: relocalizador con Lucas-Kanade para `Tracker`, como la NCC.
	- `Tracker.update` acepta `relocalizerMaxAge`: con el flujo, `FACE_FLOW_MAX_MISSES` = 6.
- [x] [and] En el `Pipeline`:
	- el gris, una vez por fotograma para caras y matrículas;
	- fotograma clave cada `FACE_DETECT_EVERY` = 3, o si falló el flujo de alguna cara, o si no hay fotograma anterior;
	- con flujo, la NCC no se usa.
	- *Tests:* `FaceFlowTest` (6): sigue a sus puntos entre detecciones; si el flujo falla, pide detectar y va a velocidad constante; sin fotograma anterior; se borra tras 6 sin detector; puntos nuevos al detectarla; una cara nueva se tapa en su fotograma. 77 en total.
- [x] [and] "Depuración": botón "Caras: detector cada 3 + flujo / en cada fotograma" (el de la NCC se desactiva con el flujo) y la línea de caras dice el modo.
- [ ] [and] **Probar en el POCO:**
	- fps y "det" con el flujo y sin él;
	- si se notan tirones (los fotogramas clave siguen tardando ~70 ms);
	- caras moviéndose, entrando en plano y girando la cabeza;
	- máscaras "fantasma" al tapar la cara con la mano.
	- *Primera impresión (2026-12-03):* el seguimiento de las caras cercanas es bastante bueno. Falta probar las lejanas.
- [ ] (Si hay tirones) El detector de caras en un hilo aparte, como las matrículas, trayendo sus detecciones al presente con el flujo.
- [x] **Con varias caras, 2 fps en el POCO** (2026-12-03). Causa encontrada: una llamada a Lucas-Kanade (ida y vuelta) por cara y por matrícula, y cada una reconstruye las pirámides de los dos fotogramas enteros. Ahora, una sola llamada por fotograma para todas las caras (`Relocalizer.prepare`) y otra para todas las matrículas (`PointFlow.trackAll`). En el PC, con 20 caras: 78 ms → 15 ms. *Tests:* 4 nuevos (una llamada con varias caras y con varias matrículas; en un fotograma clave, solo las no detectadas; `trackAll`). 116 en total.
	- El overlay dice en qué porcentaje de fotogramas se ejecuta YuNet: con muchas caras, si el flujo de alguna falla, el siguiente fotograma es clave.
- [x] [and] **Probado en el POCO con varias caras** (2026-12-03): con ~30 caras, de 2 a ~12 fps. Decidido con el usuario: se deja así, porque lo normal no son multitudes.
	- Si algún día hace falta más, lo siguiente sería, mirando antes la línea de etapas ("trk", "det") y "YuNet en el N %":
		- relajar el fotograma clave forzado (CLAUDE.md §5.1 pide preguntar);
		- un tope de puntos por fotograma (con 30 caras son 600);
		- el detector en un hilo aparte;
		- la optimización final (arriba).

## Hito 6 — (Opcional) Gesto de consentimiento (rama `consentimiento`, 2026-12-03)

Decidido con el usuario (D4): se hacen el H6 y el H7, en la misma rama. Alcance: alta en la lista blanca (solo firmas, en el almacenamiento interno, con borrado) y gesto ligado al track, sin guardar nada.

- [x] MediaPipe Gesture Recognizer (`Open_Palm`): `tasks-vision` 1.3.0 y `gesture_recognizer.task` (8,4 MB, fuera de git). Obliga a subir minSdk de 26 a 28. `consent/PalmFinder.kt`.
- [x] Palma ≥ 3 s junto a la cara (a su lado o por encima), y cara de frente según los puntos de YuNet. `ConsentGeometry` + `FaceConsent`.
- [x] Si hay ambigüedad (dos caras cerca de la palma), no hay consentimiento.
- [x] El consentimiento va ligado al track: se pierde si el track deja de estar confirmado o toca a otro. En "Depuración", "destapada (gesto)" y el progreso de la palma.
- [x] *Tests:* `ConsentGeometryTest` (4) y `FaceConsentTest` (11): 3 s, la palma que desaparece, de perfil, palma ambigua, sin confirmar, tocando a otra cara…
- [ ] [and] **Probar en el POCO:** gesto con una y con dos personas, de perfil, al cruzarse, con la mano tapando la cara; coste (etapa "cons").
	- *Primera prueba (2026-12-03):* funciona bien. Falta probarlo con la mano izquierda: el código no distingue manos (la zona es simétrica y MediaPipe da "Open_Palm" con las dos).
	- [x] **Una mano tapando media cara la destapaba:** la zona de la palma incluía la propia cara. Ahora una palma sobre una cara (su caja + 25 % por lado) no cuenta para nadie. `PALM_FACE_EXCLUSION`; *tests:* 2 más en `ConsentGeometryTest`.
	- [x] **A veces costaba que el gesto contara** (y por eso no salía con la mano izquierda: el código no distingue manos). Tres cambios, sin saber aún cuál pesa más:
		- MediaPipe sobre el fotograma entero (antes, reducido a 320 px: puntos de la mano peores);
		- en modo VIDEO (sigue la mano entre búsquedas) en vez de IMAGE;
		- un momento sin confirmar la cara ya no tira lo que llevaba la palma (cuenta como un momento sin palma, ≤ 600 ms).
		- En "Depuración": cada mano que ve MediaPipe, con su gesto, su puntuación y por qué no cuenta; y "de lado" en las caras. *Tests:* 3 más (`FaceConsentTest` 2, `ConsentGeometryTest` 1). 121 en total.
	- [x] Probado (2026-12-03): **va mucho mejor**. Pero a veces, viéndose la palma y la cara, la cuenta no empezaba, o se paraba y volvía a empezar. Dos causas probables, corregidas:
		- con la mano al lado, YuNet a veces no ve la cara en un fotograma clave y la cara queda sin confirmar, y entonces la palma no contaba. Ahora cuenta si el flujo sigue encontrando la cara (`FaceView.tracked`); el gesto se sigue dando solo con la cara confirmada;
		- `PALM_GAP_MS` de 600 ms a 1 s: las manos se buscan cada 150–300 ms, y dos fallos seguidos de MediaPipe ya reiniciaban la cuenta.
		- *Tests:* 2 más en `FaceConsentTest`. 123 en total.
	- [ ] [and] **Probar en el POCO** si ahora cuesta menos, con las dos manos. Si sigue costando, mirar en "Depuración" qué dice la mano: si sale con puntuación baja, bajar `PALM_MIN_SCORE` (0,6); si sale "de lado", el límite de frente; si se pierde a ratos, subir `PALM_GAP_MS` (600 ms).
- [x] **Galería del gesto, solo en memoria** (`SessionGallery`, 2026-12-03). En el POCO, repetir el gesto cada vez que la cara se perdía un momento era molesto. Decidido con el usuario: quien hace el gesto queda recordado en memoria (5 firmas de SFace, como mucho 20 personas), y si vuelve se le reconoce como a la lista blanca. Nada en disco; "Olvidar gestos" en el diálogo de la lista blanca. *Tests:* `SessionGalleryTest` (6).
- [ ] [and] **Probar en el POCO:** gesto, salir de plano y volver (y girar o tapar la cara un momento): ¿se destapa sola en ~1 s? Que otra persona que entra después no herede el gesto. "Olvidar gestos".

## Hito 7 — (Opcional) Lista blanca con SFace (rama `consentimiento`, 2026-12-03)

- [x] `FaceRecognizerSF` con `alignCrop`, usando los puntos de YuNet: `consent/SFaceEmbedder.kt`. SFace de opencv_zoo (fp32, 38,7 MB, fuera de git; sha256 `0ba9fbfa…4e79`).
- [x] Alta con consentimiento explícito (texto y nombre), 5 firmas de una sola cara de frente (`Enrollment`), almacenamiento interno atómico (`WhitelistStore`), sin fotos y sin copias de seguridad, y opción de borrar a una persona.
- [x] Histéresis 4/6, y vuelta a `ANON` en cuanto un reconocimiento falla, si se borra a la persona, si el track deja de estar confirmado o si toca a otro track.
- [x] *Tests:* `WhitelistTest` (6), `EnrollmentTest` (5) y el `cover` con caras destapadas en `TrackerTest`. 104 en total.
- [x] ~~**Umbral (0,5) sin calibrar.**~~ Calibrado con LFW: 0,45 (más abajo). Para un FAR muy bajo hace falta un conjunto con identidades (por ejemplo, LFW, descarga). Hasta entonces, más estricto que el de opencv_zoo (0,363).
- [ ] [and] **Probar en el POCO:**
	- alta (una persona, y otra entrando en plano a mitad);
	- reconocimiento de frente, de lado y con poca luz;
	- que no destape a otra persona;
	- borrado;
	- coste de SFace en los fotogramas clave.
- [x] Primera prueba en el POCO (2026-12-03): funciona ("qué locurote"). Pero:
	- desaparecía el botón de "Depuración": no cabían 4 botones en la barra. Corregido, con anchos iguales;
	- se laguea bastante más;
	- a poca distancia ya no reconoce a quien está en la lista blanca;
	- al girar la cara o taparla, unos fotogramas de máscara: es lo esperado (fail-closed) y no molesta.
- [x] **SFace y MediaPipe en un hilo aparte (`ConsentWorker`), y MediaPipe en la GPU** (con la CPU de reserva), decidido con el usuario. El hilo de análisis solo hace lo barato.
- [x] **Umbral calibrado con LFW: 0,5 → 0,45** (decidido con el usuario; LFW descargado con scikit-learn en `data/lfw/`, 213 MB, fuera de git).
	- `lab/eval/sface_calibration.py`: 7701 fotos, la distancia simulada reduciendo las fotos (cara de 32 a 80 px) y volviendo a detectar con YuNet.
	- Datos: 3000 parejas de la misma persona y ~303 000 de distintas.
	- Con 0,45: FAR 0,002 % (1 de cada 50 000) y TAR 92–96 % en el caso de la app (alta de cerca, reconocimiento a W px).
	- Con 0,5 se perdía el 9–15 % de las buenas, y por eso costaba destaparse con 4 de 6. El 0,363 de opencv_zoo es un FAR del 0,1 %. Tabla en `ARCHITECTURE.md` §3.8.
	- En LFW, el tamaño apenas influye.
- [x] **SFace sobre el fotograma entero**, no sobre la imagen de detección: con la detección a 320 o 480 px, la cara tenía menos píxeles. `Detection.scaled` (con test).
- [ ] [and] **Volver a probar en el POCO:** *primera impresión (2026-12-03):* el reconocimiento es bueno, el alta no se deja hacer con otras personas en plano y parece que no destapa a nadie más, aunque esto último aún no está confirmado. Queda: reconocimiento a 1–2 m (también con la detección a 480 y 320), fps, "consentimiento: hilo … ms · manos: GPU/CPU"; y, sobre todo, que no destape a otras personas.
- [ ] (Si pesa) SFace en int8 (~10 MB; 99,32 % frente a 99,40 % en opencv_zoo).

## Hito 8 — (Opcional) Medición de fugas

- [ ] Grabar vídeos de prueba y anotarlos (`lab/eval/annotate.py`: fotogramas clave e interpolación).
- [ ] Modo "procesar vídeo" en la app, que vuelca a JSON las cajas tapadas en cada fotograma.
- [ ] `lab/eval/leak_rate.py`: comparar el modo clásico con YuNet, y el tracker v1 con v2 y v3.
