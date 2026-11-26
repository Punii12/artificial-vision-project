# Arquitectura

Complementa `CLAUDE.md` con lo que la especificación no fija: cómo encajan la app y `lab/`, qué se tapa exactamente en cada fotograma, cómo se organiza la app por dentro, los formatos de intercambio y los riesgos técnicos. Si algo de aquí contradice `CLAUDE.md`, manda `CLAUDE.md` y se corrige este fichero.

---

## 1. Un solo pipeline

```
          lab/ (Python, PC)                                    android/ (Kotlin, móvil)
 ┌───────────────────────────────┐                   ┌──────────────────────────────────────────┐
 │ anon/      primitivas NumPy   │                   │ Pipeline.kt  ← el único pipeline completo │
 │            + tests vs OpenCV  │                   │   detect/  YuNet | clásico (Haar ∪ HOG)  │
 │ train/     SVM (HOG)          │──► models/ ──────►│   track/   v1 IoU · v2 NCC · v3 ORB      │
 │ export/    → JSON             │   (assets/models) │   anonymize/  render/  record/           │
 │ explore/   YuNet en el PC     │                   │                                          │
 │ eval/      (opcional)         │◄── JSON de cajas ─│ (opcional) modo "procesar vídeo"          │
 └───────────────────────────────┘                   └──────────────────────────────────────────┘
```

- `lab/` sirve para **aprender y entrenar**. No contiene un segundo pipeline.
- Las primitivas clásicas existen dos veces: en NumPy (la nuestra) y en OpenCV (la que usa la app). Un test en `lab/` comprueba que dan lo mismo.
- YuNet es el mismo ONNX con el mismo OpenCV en el PC y en el móvil. Así, `lab/explore/` sirve para probar umbrales y resoluciones rápido antes de tocar la app.

---

## 2. Qué se tapa en cada fotograma

```
tapar = (todas las detecciones de este fotograma, estén asociadas a un track o no)
      ∪ (todos los tracks cuyo estado ≠ VISIBLE, incluidos los perdidos con edad ≤ MAX_AGE)
```

- Una detección se tapa **en el mismo fotograma** en que aparece, sin esperar a crear ni asociar su track.
- Un track perdido sigue tapado durante `MAX_AGE`, con un margen que crece en cada fotograma. Así cubre la cara aunque se haya movido.
- Toda caja se amplía `ANON_MARGIN` antes de pixelar.
- Mientras no existan el gesto ni la lista blanca, ningún track llega a `VISIBLE`, de modo que se tapa todo.

### Estados de un track de cara (cuando haya gesto o lista blanca)

| De | A | Cuándo |
|---|---|---|
| (nuevo) | `ANON` | Siempre. |
| `ANON` | `VISIBLE` | Gesto completado, o reconocido en ≥ 4 de los últimos 6 intentos. |
| `VISIBLE` | `ANON` | Falla un reconocimiento; el track no se confirma en este fotograma; o se solapa con otro track o detección (posible salto de identidad). |
| cualquiera | (borrado) | Perdido durante más de `MAX_AGE`. Mientras tanto, sigue tapado. |

---

## 3. App

### 3.1 Captura → proceso → pantalla

```
CameraX ImageAnalysis  (640×480, RGBA_8888 ya rotado por CameraX, STRATEGY_KEEP_ONLY_LATEST, un hilo de análisis)
  └─► FrameConverter: copia a un Mat RGBA propio (sin el relleno de cada fila); espeja con la cámara frontal
        └─► Pipeline.process(rgba): Mat RGBA anonimizado
              ├─► SurfaceView: se pinta desde el propio hilo de análisis (lockCanvas)
              └─► si se graba: Surface de MediaRecorder (lockHardwareCanvas), mismo bitmap
```

- **Ni `Preview` ni `VideoCapture` de CameraX** (principios 3 y 4).
- Si `Pipeline.process` lanza una excepción, ese fotograma no se pinta. Nunca se pinta el fotograma crudo como alternativa.
- `KEEP_ONLY_LATEST` descarta fotogramas si el proceso va lento. No es una fuga, porque un fotograma descartado tampoco se muestra.
- **Primero se rota y luego se hace todo lo demás.** Detección, tracker, pixelado y dibujo trabajan en el mismo sistema de coordenadas. La única transformación entre la detección y el pixelado es un cambio de escala de 320×240 a 640×480, y esa función tiene tests. Un error de coordenadas taparía el sitio equivocado, que es la forma más tonta de tener una fuga.
- **Conversión de formato (decidido en el H1):**
	- CameraX entrega RGBA ya rotado (`OUTPUT_IMAGE_FORMAT_RGBA_8888` + `setOutputImageRotationEnabled(true)`); la conversión y el giro los hace en código nativo.
	- Para YuNet, el RGBA se reduce a la resolución de detección y se pasa a BGR.
	- Si algún día la conversión pesa en el overlay ("conv"), la alternativa es pedir YUV y sacar el gris del plano Y.

### 3.2 Decisiones de la app

| Decisión | Por qué |
|---|---|
| **Kotlin** | Es el lenguaje por defecto de Android; la documentación y los ejemplos de CameraX y MediaPipe están en Kotlin. Rinde igual que Java, porque el trabajo pesado lo hace OpenCV en C++. |
| **Views + `SurfaceView`**, no Compose | Una pantalla que se repinta 30 veces por segundo se controla mejor con una `SurfaceView`. La interfaz es mínima: unos pocos botones. |
| **OpenCV 4.14 desde Maven Central** | Sin importar el SDK a mano. Se inicializa con `OpenCVLoader.initLocal()`. Se queda en 4.x porque en la 5.x Haar y HOG pasaron a contrib. |
| **`ComponentActivity`, sin AppCompat ni Material** | No los necesitamos; usamos el tema de la plataforma y una dependencia menos. |
| **Solo `arm64-v8a`** | El POCO X5 Pro es arm64, y la APK pesa mucho menos. |
| **minSdk 26, compileSdk/targetSdk 37** | Cubre prácticamente todos los móviles actuales. El POCO X5 Pro salió con Android 12 y se ha actualizado después, así que queda cubierto de sobra. |
| **Orientación fija en vertical** en la v1 | Simplifica la rotación. Se puede abrir más adelante. |
| **Lógica en Kotlin puro** (cajas, IoU, NMS, tracker, estados, escalado) | Se testea con JUnit en el PC, sin móvil y sin OpenCV. OpenCV solo aparece en los bordes (conversión, detectores, pixelado). |
| **Sin audio** en la grabación v1 | La voz también identifica. Se decidirá más adelante. |

### 3.3 Paquetes (`dev.outis`)

```
camera/      CameraController (CameraX), FrameConverter (ImageProxy RGBA → Mat, espejo), copyRows (Kotlin puro)
detect/      FaceDetector (interfaz), Detection, YuNetFaceDetector,
             [hito 4] HaarFaceDetector, HogFaceDetector, ClassicFaceDetector (unión + NMS)
geom/        Box (con iou), IntRect, IntSize, Geometry (Kotlin puro; gemelo de lab/anon/boxes.py)
track/       Track, Tracker, greedyIouMatch (Kotlin puro), [hito 4] NccRelocalizer, CameraMotion (ORB + RANSAC)
anonymize/   Pixelator
render/      SurfaceRenderer (dibuja el fotograma y el overlay), FrameStats (fps y ms por etapa), DebugOverlay
record/      [hito 3] Recorder (MediaRecorder + Surface → MediaStore)
ui/          MainActivity
Pipeline.kt  Config.kt  Assets.kt (copia el ONNX y las XML de assets/ a filesDir, porque OpenCV necesita una ruta de fichero)
```

```kotlin
interface FaceDetector {
    fun detect(bgr: Mat): List<Detection>   // cajas en coordenadas de `bgr`
}
data class Detection(val box: Box, val score: Float, val landmarks: FloatArray?)  // YuNet: 5 puntos
```

El modo de detección (YuNet o clásico) se cambia con un interruptor en la interfaz. Cuando está activo el modo clásico se muestra el aviso "modo clásico (demo)", porque tapa peor.

### 3.4 Pixelado

- Se recorta la caja con margen, ajustada a los bordes de la imagen.
- Se reduce a `PIXELATE_BLOCKS × PIXELATE_BLOCKS` con `INTER_AREA`, que hace la media de cada bloque.
- Se vuelve a ampliar con `INTER_NEAREST`.
- Equivale a `lab/anon/pixelate.py`, que lo implementa a mano con NumPy.

### 3.5 Tracker v1 (decidido en el H2)

```
Tracker.update(detecciones en coordenadas del fotograma) → qué se tapa (cajas con el margen ya aplicado)
  1. greedyIouMatch(cajas de los tracks, detecciones, TRACK_IOU_MIN)
  2. track asociado   → caja = su detección, misses = 0
     track sin pareja → misses + 1; si misses > TRACK_MAX_AGE, se borra
     detección libre  → track nuevo
  3. tapar = detecciones.expanded(ANON_MARGIN)
           ∪ tracks perdidos.expanded(ANON_MARGIN + TRACK_MARGIN_GROWTH · misses)
```

- **Coordenadas del fotograma completo**, no de la imagen de detección. Así, cambiar la resolución de detección desde "Depuración" no descoloca los tracks.
- **Se cuenta en fotogramas procesados, no en tiempo.** Si baja el ritmo, un track perdido dura más tiempo, que es el lado seguro. Los fotogramas que descarta `KEEP_ONLY_LATEST` no cuentan, pero tampoco se muestran.
- **Un track perdido no se mueve:** se queda en su última caja y el margen crece de forma lineal. Predecir su posición es cosa de la v2 (NCC) y la v3 (homografía).
- **La asociación usa la última caja detectada**, no la ampliada. Si la cara se ha movido demasiado mientras estaba perdida, se abre un track nuevo; el viejo sigue tapado hasta `TRACK_MAX_AGE`, así que no hay fuga, solo un id nuevo.
- **No hace falta que un track se confirme** en varios fotogramas antes de taparlo (el `min_hits` de SORT): toda detección se tapa desde el primer fotograma. A cambio, un falso positivo deja un recuadro pixelado ~0,5 s, que se acepta por el principio 2.
- Si un recuadro de un track perdido se solapa con una detección, se pixelan los dos. La zona común se pixela dos veces, y sigue siendo una media por bloques.

---

## 4. `lab/`

```
lab/anon/      config.py  pixelate.py  nms.py  hog.py  ncc.py  orb_homography.py  …  (primitivas propias)
lab/train/     train_face_svm.py  train_plate_svm.py
lab/export/    export_models.py
lab/explore/   yunet_webcam.py y otros scripts sueltos para probar ideas
lab/tests/     tests con imágenes sintéticas
```

- **Tests:** solo con imágenes sintéticas (texturas, figuras y secuencias generadas), para que no haya caras reales en git. Los que necesitan datos reales llevan `@pytest.mark.data` y se saltan si no existe `data/`.
- **Notebooks:** `nbstripout` instalado como filtro de git, para que nunca se suban sus salidas (que pueden contener caras).

---

## 5. Formatos de intercambio

### Modelos que exporta `lab/` (fuera de git)

```json
// face_hog_svm.json  (también plate_hog_svm.json, con una ventana de 112×24)
{ "win": [64, 64], "block": [16, 16], "stride": [8, 8], "cell": [8, 8], "nbins": 9,
  "detector": [w0, w1, …, b], "hit_threshold": 0.0 }
```

**Convención del SVM:**
- El SVM se entrena con la clase positiva = 1, así que la puntuación es `w·x + b`.
- `HOGDescriptor.setSVMDetector` espera exactamente `[w…, b]`, y marca una ventana si `w·x + b ≥ hitThreshold`.
- Un test comprueba que una misma ventana obtiene la misma puntuación con NumPy y con `cv2.HOGDescriptor`.

### Modelos de terceros (en git, en `assets/`)

- `yunet.onnx`: `face_detection_yunet_2023mar.onnx` de opencv_zoo, con licencia MIT (en `yunet_LICENSE.txt`).
	- 232 589 bytes; sha256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
	- `lab/` usa este mismo fichero (`config.YUNET_MODEL`).
- `cascades/*.xml`: las cascadas Haar de OpenCV, con licencia BSD.

### (Opcional) Medición

- **Anotaciones:** un JSON por vídeo con `{frame, x, y, w, h, kind}`, hechas en fotogramas clave e interpoladas.
- **Volcado de la app:** un JSON por vídeo con las cajas tapadas en cada fotograma (nunca el vídeo).
- **Fuga:** una caja anotada que no queda tapada al menos en un 90 %.

---

## 6. Riesgos técnicos

| # | Riesgo | Mitigación |
|---|---|---|
| R1 | Mostrar el fotograma crudo, ya sea con una vista previa con overlay o tras un error | Solo se pintan fotogramas procesados (principio 3, §3.1). |
| R2 | Errores de coordenadas al rotar, espejar o escalar, que tapan el sitio equivocado | Rotar antes de detectar; una única transformación (escala) con tests. |
| R3 | YuNet no detecta caras de perfil extremo, tapadas (mascarillas, manos), muy pequeñas, movidas o con poca luz | Umbral de puntuación bajo y persistencia del tracker. Probar casos difíciles en `lab/explore/`. |
| R4 | Caras pequeñas a la resolución de detección de 320×240 | Si sobran fps en el POCO, detectar a 640×480 (`DETECT_WIDTH`). |
| R5 | Un umbral bajo pixela cosas que no son caras | Es aceptable por el principio 2. Se ajusta a ojo con el interruptor del umbral en el overlay de depuración. |
| R6 | Nuestro HOG en NumPy ≠ `cv2.HOGDescriptor` (orden de bloques, ventana gaussiana, interpolación) | Test de equivalencia. **Plan B:** entrenar el SVM que se exporta con descriptores de `cv2.HOGDescriptor` y dejar el nuestro como ejercicio, con su diferencia medida. |
| R7 | Matrículas pequeñas a la resolución de detección | Buscar las candidatas a 640×480 si hace falta. |
| R8 | La homografía supone una escena plana o que la cámara solo gira | El NCC corrige en una ventana de 2×. |
| R9 | Salto de identidad del tracker estando en `VISIBLE` | Si se solapa con otro track, vuelve a `ANON` (§2). |
| R10 | El pixelado con bloques medianos se puede revertir en parte con redes (McPherson, Shokri y Shmatikov, 2016) | Pocos bloques por lado. Valorar una opción de relleno sólido. |
| R11 | Xiaomi (MIUI/HyperOS) mata los procesos en segundo plano y bloquea instalar por USB | La app solo trabaja en primer plano. Para `adb install`, activar "Instalar vía USB" en las opciones de desarrollador. |
