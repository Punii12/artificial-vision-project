# Arquitectura

Complementa `CLAUDE.md` con lo que la especificación no fija: cómo encajan la app y `lab/`, qué se tapa exactamente en cada fotograma, cómo se organiza la app por dentro, los formatos de intercambio y los riesgos técnicos. Si algo de aquí contradice `CLAUDE.md`, manda `CLAUDE.md` y se corrige este fichero.

---

## 1. Un solo pipeline

```
          lab/ (Python, PC)                                    android/ (Kotlin, móvil)
 ┌───────────────────────────────┐                   ┌──────────────────────────────────────────┐
 │ anon/      primitivas NumPy   │                   │ Pipeline.kt  ← el único pipeline completo│
 │            + tests vs OpenCV  │                   │   detect/  YuNet | clásico (Haar ∪ HOG)  │
 │ train/     SVM (HOG) · CNN    │──► models/ ──────►│            vehículos → matrículas, flujo │
 │ export/    → JSON · ONNX      │   (assets/models) │   track/   v1 IoU · v2 NCC · v3 ORB      │
 │ explore/   YuNet en el PC     │                   │   anonymize/  render/  record/           │
 │ eval/      (opcional)         │◄── JSON de cajas ─│ (opcional) modo "procesar vídeo"         │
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
- Un track perdido sigue tapado durante `MAX_AGE`. Su caja sigue moviéndose a la velocidad que traía la cara, sin cambiar de tamaño, para cubrirla aunque se haya movido.
- Con el flujo óptico (§3.5d), el detector solo se ejecuta 1 de cada 3 fotogramas. En los demás, todos los tracks están "sin detección" y se tapan donde los lleva el flujo; un track que el flujo no encuentra se tapa a velocidad constante, como arriba.
- Toda caja se amplía `ANON_MARGIN` antes de pixelar.
- Mientras no existan el gesto ni la lista blanca, ningún track llega a `VISIBLE`, de modo que se tapa todo.

### Estados de un track de cara (gesto y lista blanca, §3.8)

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
  └─► FrameConverter: copia a un Mat RGBA propio (sin el relleno de cada fila); espeja con la cámara frontal;
      gira según el móvil (DeviceRotation) para que el mundo quede derecho
        └─► Pipeline.process(rgba): Mat RGBA anonimizado
              └─► FrameBitmap: un solo Bitmap por fotograma
                    ├─► SurfaceView: se pinta desde el propio hilo de análisis (lockHardwareCanvas), + overlay de depuración
                    └─► si se graba: Surface de MediaRecorder (EGL + GLES 2), el mismo bitmap, sin overlay
```

- **Ni `Preview` ni `VideoCapture` de CameraX** (principios 3 y 4).
- Si `Pipeline.process` lanza una excepción, ese fotograma no se pinta. Nunca se pinta el fotograma crudo como alternativa.
- `KEEP_ONLY_LATEST` descarta fotogramas si el proceso va lento. No es una fuga, porque un fotograma descartado tampoco se muestra.
- **Primero se rota y luego se hace todo lo demás.** Detección, tracker, pixelado y dibujo trabajan en el mismo sistema de coordenadas. La única transformación entre la detección y el pixelado es un cambio de escala de 320×240 a 640×480, y esa función tiene tests. Un error de coordenadas taparía el sitio equivocado, que es la forma más tonta de tener una fuga.
- **El fotograma sigue la orientación física del móvil (decidido en el H3, 2026-11-26).**
	- **Problema:** la interfaz está fija en vertical, así que CameraX siempre gira el fotograma como si el móvil estuviera en vertical. Con el móvil en horizontal, la pantalla se veía bien (gira con el móvil, como un visor), pero en el fotograma las caras quedaban tumbadas 90° y YuNet casi no las detectaba, ni siquiera las cercanas. Era una fuga grave, y el vídeo además salía girado.
	- **Solución:** un `OrientationEventListener` da el giro físico del móvil. `DeviceRotation` (Kotlin puro, con tests) lo redondea a 0/90/180/270, con histéresis (`ROTATION_HYSTERESIS_DEG`) para que no salte con el móvil inclinado a 45°.
	- `FrameConverter` gira el fotograma eso mismo con `Core.rotate`, después del espejo de la frontal, para que el mundo quede derecho. A partir de ahí, todo (detección, tracker, pixelado, grabación) trabaja con el fotograma derecho.
	- `SurfaceRenderer` lo pinta girado al revés, así que quien sostiene el móvil lo ve igual que antes. El giro se lee una sola vez por fotograma, de modo que es el mismo al enderezar y al pintar.
	- **Coste:** un `Core.rotate` de 640×480 RGBA (~1 ms), solo cuando el móvil no está en vertical.
	- Con el móvil inclinado (~45°), las caras siguen llegando torcidas; YuNet aguanta unos ±30°.
	- Al girar el móvil, los tracks perdidos se quedan unos fotogramas (≤ `TRACK_MAX_AGE`) en las coordenadas de antes: tapan de más, nunca de menos.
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
| **minSdk 28, compileSdk/targetSdk 37** | Cubre prácticamente todos los móviles actuales. Era 26; MediaPipe `tasks-vision` 1.3 (el gesto de consentimiento, H6) pide 28 (Android 9). El POCO X5 Pro salió con Android 12 y se ha actualizado después, así que queda cubierto de sobra. |
| **Interfaz fija en vertical** | Simplifica la interfaz. Ojo: el fotograma no está fijo, sigue la orientación física del móvil (§3.1); si no, en horizontal no se detectan caras. |
| **Lógica en Kotlin puro** (cajas, IoU, NMS, tracker, estados, escalado) | Se testea con JUnit en el PC, sin móvil y sin OpenCV. OpenCV solo aparece en los bordes (conversión, detectores, pixelado). |
| **Sin audio** en la grabación v1 | La voz también identifica. Se decidirá más adelante. |

### 3.3 Paquetes (`dev.outis`)

```
camera/      CameraController (CameraX), FrameConverter (ImageProxy RGBA → Mat, espejo, giro),
             copyRows y DeviceRotation (Kotlin puro)
detect/      FaceDetector (interfaz), Detection, YuNetFaceDetector, HaarFaceDetector (frontal ∪ perfil ∪ perfil
             espejado + NMS), nms (Kotlin puro; gemelo de lab/anon/nms.py),
             [hito 4b] HogFaceDetector, ClassicFaceDetector (Haar ∪ HOG + NMS),
             PlateDetector (CNN de matrículas, OpenCV DNN), decodeCenterNet (Kotlin puro; gemelo de
             lab/anon/centernet.py::decode), PlateSearch (Kotlin puro; gemelo de lab/anon/plate_search.py),
             PlateFinder (vehículos → matrículas) y PlateWorker (su hilo)
geom/        Box (con iou), IntRect, IntSize, Geometry (Kotlin puro; gemelo de lab/anon/boxes.py),
             Homography (Kotlin puro; map ≡ lab/anon/orb_homography.py::apply_homography)
track/       Track, Tracker, Relocalizer, greedyIouMatch, nccSearchRect (Kotlin puro),
             NccRelocalizer (v2, OpenCV), CameraMotion (v3: ORB + RANSAC, OpenCV),
             PlateTracker (matrículas con flujo óptico) y FaceFlow (caras con flujo óptico) (Kotlin puro),
             FlowBox (mover una caja con sus puntos, Kotlin puro), LkFlow (Lucas-Kanade, OpenCV)
anonymize/   Pixelator
render/      FrameBitmap (Mat → Bitmap, uno por fotograma), SurfaceRenderer (dibuja el fotograma y el overlay),
             FrameStats (fps y ms por etapa), DebugOverlay
record/      Recorder (MediaRecorder + Surface → MediaStore, Movies/Outis), EglFrameWriter (Bitmap → Surface con EGL)
ui/          MainActivity
Pipeline.kt  Config.kt  Assets.kt (copia el ONNX y las XML de assets/ a filesDir, porque OpenCV necesita una ruta de fichero)
```

```kotlin
interface FaceDetector {
    fun detect(bgr: Mat): List<Detection>   // cajas en coordenadas de `bgr`
}
data class Detection(val box: Box, val score: Float, val landmarks: FloatArray?)  // YuNet: 5 puntos
```

El modo de detección (YuNet o clásico) se cambia con el botón "Detector" del panel de "Depuración". Cuando está activo el modo clásico se muestra arriba el aviso "Modo clásico (demo): deja escapar más caras", porque tapa peor. El aviso es una vista, así que no acaba en el vídeo.

- `Pipeline.detector` se puede cambiar en marcha; se aplica en el siguiente fotograma, y el tracker sigue igual.
- Al pasar al modo clásico, la detección baja a `CLASSIC_DETECT_LONG_SIDE` = 320 px, porque son tres cascadas. Al volver a YuNet, vuelve a 640 px. El botón de resolución sigue funcionando en los dos modos.
- **`HaarFaceDetector` (decidido en el H4a):**
	- se ejecutan tres cascadas: frontal, perfil y perfil sobre la imagen espejada, porque la de perfil solo ve un lado;
	- las cajas de la imagen espejada se devuelven con x' = ancho − x − w;
	- las tres listas se juntan con NMS (IoU 0,3), puntuando cada caja con sus votos (`detectMultiScale2`).
	- Cada cascada equivale a `lab/anon/haar.py::detect`, que da exactamente lo mismo que OpenCV.

### 3.4 Pixelado

- Se recorta la caja con margen, ajustada a los bordes de la imagen.
- Se reduce con `INTER_AREA`, que hace la media de cada bloque, a `PIXELATE_BLOCKS` bloques en el lado largo (bloques casi cuadrados).
- **Bloque mínimo:** si así los bloques medirían menos de `PIXELATE_MIN_BLOCK_PX` (8 px), se usan bloques de ese tamaño y, por tanto, menos bloques. Afecta a las caras lejanas: una de ~25 px (~32 px con el margen) queda en 4×4 bloques de 8 px, en vez de 8×8 bloques de 4 px que casi no se distinguían de la cara sin tapar. El pixelado solo se hace más grueso, nunca más fino (`Geometry.blockCounts` ≡ `lab/anon/boxes.py::block_counts`).
- Se vuelve a ampliar con `INTER_NEAREST`.
- Equivale a `lab/anon/pixelate.py`, que lo implementa a mano con NumPy.

### 3.5 Tracker v1 (decidido en el H2)

```
Tracker.update(detecciones en coordenadas del fotograma) → qué se tapa (cajas con el margen ya aplicado)
  1. predicción: última detección + v · (misses + 1)          (velocidad constante, mismo tamaño)
  2. greedyIouMatch(cajas predichas, detecciones, TRACK_IOU_MIN)
  3. track asociado   → v ← v + α · (desplazamiento del centro / (misses + 1) − v); caja = su detección; misses = 0
     track sin pareja → misses + 1 (su caja pasa a ser la predicha); si misses > TRACK_MAX_AGE, se borra
     detección libre  → track nuevo, con v = 0
  4. tapar = detecciones.expanded(ANON_MARGIN)
           ∪ tracks perdidos: caja predicha.expanded(ANON_MARGIN)
```

α = `TRACK_VELOCITY_SMOOTHING` (0,5): media exponencial, para que el temblor de las cajas de YuNet no se convierta en velocidad.

- **Coordenadas del fotograma completo**, no de la imagen de detección. Así, cambiar la resolución de detección desde "Depuración" no descoloca los tracks.
- **Se cuenta en fotogramas procesados, no en tiempo.** Si baja el ritmo, un track perdido dura más tiempo, que es el lado seguro. Los fotogramas que descarta `KEEP_ONLY_LATEST` no cuentan, pero tampoco se muestran.
- **Un track perdido se mueve a velocidad constante y no crece.** Al principio se quedaba quieto en su última caja y el margen crecía 0,05 por fotograma durante 15 fotogramas. De cerca acababa tapando casi toda la pantalla, así que se cambió (2026-11-26) por la predicción a velocidad constante y `TRACK_MAX_AGE` = 5. Si la cara frena o gira mientras está perdida, la predicción se pasa de largo, pero en 5 fotogramas el error es pequeño. La v2 (NCC) y la v3 (homografía) afinarán esa predicción.
- **La asociación usa la caja predicha**, no la ampliada ni la última detectada. Así, una cara rápida o que vuelve tras unos fotogramas perdida conserva su track. Si aun así no casa, se abre un track nuevo; el viejo sigue tapado hasta `TRACK_MAX_AGE`, así que no hay fuga, solo un id nuevo.
- **La velocidad se mide entre detecciones.** Si un track vuelve tras k fotogramas perdido, el desplazamiento se divide entre k + 1. Si se dividiera entre 1, la velocidad saldría multiplicada.
- **No hace falta que un track se confirme** en varios fotogramas antes de taparlo (el `min_hits` de SORT): toda detección se tapa desde el primer fotograma. A cambio, un falso positivo deja un recuadro pixelado ~0,2 s, que se acepta por el principio 2.
- Si un recuadro de un track perdido se solapa con una detección, se pixelan los dos. La zona común se pixela dos veces, y sigue siendo una media por bloques.

### 3.5b Tracker v2: relocalización por NCC (decidido en el H4c, 2026-12-02)

> **Apagado por defecto** (`TRACK_USE_NCC` = false). Al probarlo en el móvil, cuando la cara desaparecía, la máscara se iba detrás de otros objetos: la NCC siempre encuentra un máximo en la ventana, aunque la cara ya no esté. Sigue disponible desde "Depuración" para compararlo con el v1. Lo que sigue describe cómo funciona cuando se enciende.

```
por fotograma, ANTES de pixelar (la NCC necesita la cara, no la máscara):
  NccRelocalizer.prepare(rgba)                     → gris a NCC_LONG_SIDE = 320 px
  Tracker.update(detecciones, ncc)
     track asociado    → detected: caja = detección; misses = 0; sinceMeasured = 0
     track sin pareja  → misses + 1; ncc.find(id, predicha):
                           plantilla en una ventana de 2× (nccSearchRect) alrededor de la predicha, matchTemplate
                           NCC ≥ 0,5 y no cae sobre una detección de este fotograma → relocalized: caja = lo encontrado
                           si no                                                    → sinceMeasured + 1
     se borra si sinceMeasured > TRACK_MAX_AGE (5)  o  misses > TRACK_NCC_MAX_AGE (24)
  NccRelocalizer.updateTemplates(tracks)           → plantilla de cada cara detectada (la 1.ª vez y cada 5 fotogramas)
```

- **Dos contadores.** `misses` cuenta los fotogramas sin YuNet. `sinceMeasured` cuenta los fotogramas sin ninguna medida, ni de YuNet ni de la NCC. Sin `Relocalizer` (botón "Tracker: v1" en "Depuración"), los dos van a la par y es exactamente el v1.
- **La NCC alarga la vida de una máscara, pero no indefinidamente** (decidido con el usuario):
	- mientras encuentre la cara, la máscara la sigue hasta `TRACK_NCC_MAX_AGE` = 24 fotogramas (~1 s) sin YuNet;
	- si deja de encontrarla, se borra a los `TRACK_MAX_AGE` = 5, como en el v1.
	- El tope es para que una plantilla enganchada al fondo no deje una máscara fantasma para siempre.
- **La velocidad también se mide con lo que encuentra la NCC.** Es otra medida; se divide entre `sinceMeasured + 1`.
- **Plantillas:**
	- en gris y solo en memoria, una por track; se borran con él;
	- se toman solo de detecciones de YuNet, nunca de lo que encuentra la NCC, para que no deriven hacia el fondo, y se renuevan cada `NCC_TEMPLATE_EVERY` = 5 fotogramas mientras se detecta;
	- no se guardan si miden menos de 12 px de lado o si son lisas (σ < 5). Con una plantilla lisa, OpenCV devuelve NCC = 1 en todas partes (`test_ncc.py`).
- **No robar caras.** Si lo que encuentra la NCC solapa (IoU ≥ 0,3) con una cara que YuNet sí ha detectado en ese fotograma, es otra persona, ya tapada y con su propio track. Se descarta.
- **NCC = `Imgproc.matchTemplate(TM_CCOEFF_NORMED)`**, equivalente a `lab/anon/ncc.py::ncc_map`, hecha a mano con NumPy y comprobada frente a OpenCV (diferencia < 1e-4).
- **Overlay:**
	- el recuadro de un track encontrado por NCC sale en cian, con "#id NCC misses/24";
	- el de uno predicho, en naranja, con "#id perdido sinceMeasured/5";
	- la línea de tracks dice cuántos van "por NCC".
	- El coste de la NCC va dentro de la etapa "trk".

### 3.5c Tracker v3: movimiento de la cámara con ORB + RANSAC (decidido en el H4d, 2026-12-02)

> **Apagado por defecto** (`TRACK_USE_CAMERA_MOTION` = false) hasta probarlo en el móvil. Se enciende con "Movimiento de cámara (v3)" en "Depuración", y es independiente de la NCC.

```
por fotograma, antes del tracker:
  CameraMotion.estimate(rgba, cajas de las detecciones y de los tracks)
     gris a MOTION_LONG_SIDE = 320 px; máscara = todo menos las caras ampliadas MOTION_MASK_MARGIN (50 %)
     ORB (500 puntos) → knnMatch Hamming con el fotograma anterior → ratio test (0,75)
     findHomography(RANSAC, 3 px) → H_t; si < 15 inliers, o no plausible, o primer fotograma → identidad
     H_t de la imagen reducida al fotograma: S⁻¹ · H_t · S
  Tracker.update(detecciones, H_t, ncc)
     1. cada track: última medida ← H_t(última medida)    (se mueve el centro; el tamaño no cambia)
     2. predicción = última medida + v · (sinceMeasured + 1), como en el v1
```

- **Por qué se separan cámara y cara.** En el v1, la velocidad de un track mezcla lo que se mueve la cara y lo que se mueve la cámara. Si la cámara arranca o para un barrido justo cuando YuNet pierde la cara, la predicción se equivoca.
	- Con H_t, la última medida se lleva cada fotograma a las coordenadas del actual. Así la velocidad que se mide es solo la de la cara, y la predicción suma las dos cosas.
	- Un track recién creado (velocidad 0) que se pierde durante un barrido sigue tapado donde lo lleva la cámara; en el v1 se quedaría atrás (test en `TrackerTest`).
- **Puntos solo del fondo.** Las caras (detecciones y tracks) se excluyen ampliadas un 50 %, porque las personas se mueven por su cuenta. RANSAC aguanta algún punto de un cuerpo que se cuele, pero no que lo sea casi todo (`test_orb_homography.py`).
- **Ante la duda, identidad.** Pasa con menos de 15 inliers, en el primer fotograma, cuando cambia el tamaño del fotograma (al girar el móvil o cambiar de cámara) y con una H no plausible: espejo, zoom de más del 30 % de un fotograma a otro o mucha perspectiva. Así se queda en el v1, que es lo que había.
- **Solo se mueve el centro**, como dice `CLAUDE.md` §5.2. El tamaño de la caja no cambia aunque la cámara se acerque.
- **Coste:** ORB + emparejamiento + RANSAC en 320 px, en la etapa "cam" del overlay. La línea "cámara: N inliers" dice cuántos puntos respaldan la H.
- **Lo de cada parte:** ORB y RANSAC son de OpenCV (CLAUDE.md §9). La máscara, el ratio test, la plausibilidad, aplicar H y la vuelta a la identidad están en `lab/anon/orb_homography.py`, comprobados con homografías conocidas.

### 3.5d Caras con flujo óptico: detector cada 3 fotogramas (rama `caras-flujo`, 2026-12-03)

```
cada fotograma:  gris (compartido con las matrículas)
  ¿fotograma clave? = índice % FACE_DETECT_EVERY == 0, o falló el flujo de alguna cara en el anterior,
                      o no hay fotograma anterior del mismo tamaño
  clave:     YuNet (o Haar) → detecciones
  no clave:  sin detecciones
  Tracker.update(detecciones, relocalizador = FaceFlow):
    las detecciones se asocian como siempre; cada track sin detección se mueve con el flujo de sus puntos
    (FaceFlow.find); si el flujo falla, velocidad constante (v1) y se pide un fotograma clave
  FaceFlow.end: puntos nuevos (goodFeaturesToTrack) en la caja de cada cara detectada, o si le quedan pocos
```

- **Por qué:** con el trabajo de matrículas en su hilo, el cuello de botella pasó a ser YuNet. "det" tardaba ~60 ms de los ~71 de cada fotograma (14 fps en el POCO).
- **Decidido con el usuario (2026-12-03), con N = 3.** CLAUDE.md §5.1 decía "se detecta en cada fotograma". El precio es que una cara que entra en plano puede tardar hasta 2 fotogramas en taparse.
- **Relocalizador:** el tracker ya sabía pedir a la NCC (v2) dónde estaba una cara que YuNet no veía. `FaceFlow` hace lo mismo con Lucas-Kanade: la misma pieza (`LkFlow`, y `FlowBox` para mover la caja) que las matrículas. Mueve las caras en los fotogramas sin detector, y también las que el detector pierde.
- **Fail-closed:**
	- si el flujo falla en alguna cara, el fotograma siguiente es clave, y esa cara sigue a velocidad constante mientras tanto;
	- una cara que el detector deja de ver aguanta `FACE_FLOW_MAX_MISSES` = 6 fotogramas (una detección fallida) y se borra.
	- Con la NCC eran 24, y sus máscaras se iban detrás de otras cosas cuando la cara desaparecía.
- **Coste:** el gris (~0,5 ms, compartido con las matrículas), Lucas-Kanade sobre unos 20 puntos por cara y, en los fotogramas clave, el detector. Los fotogramas clave siguen tardando lo de antes (~70 ms en el POCO) y los demás, muy poco, así que el ritmo no es uniforme. Si se notan tirones, el siguiente paso sería pasar también el detector a un hilo aparte, como las matrículas.
- **Una sola llamada a Lucas-Kanade por fotograma para todas las caras** (`Relocalizer.prepare` + `PointFlow.trackAll`, 2026-12-03). Al principio era una por cara, y cada una reconstruye las pirámides de los dos fotogramas enteros, de ida y de vuelta. En el POCO, con varias caras, la app bajaba a 2 fps. En el PC (un hilo, 640×480), ida y vuelta: 3,1 ms por cara → con 20 caras, 78 ms por separado frente a 15 ms juntas (~2,6 ms fijos + ~0,025 ms por punto). El resultado es el mismo: cada punto se sigue por separado. Las matrículas, igual.
- **Con muchas caras, YuNet se ejecuta en casi todos los fotogramas:** basta con que el flujo de una falle para que el siguiente sea clave (fail-closed). El overlay dice en qué porcentaje de fotogramas se ejecuta ("YuNet en el N %").
- **En "Depuración":**
	- botón "Caras: detector cada 3 + flujo / en cada fotograma";
	- con el flujo, el botón de la NCC se desactiva;
	- las caras seguidas por flujo salen en cian ("#id flujo m/6");
	- "det" es la media por fotograma, contando los que no son clave.

### 3.8 Consentimiento: gesto (H6) y lista blanca (H7) (rama `consentimiento`, 2026-12-03)

```
hilo de análisis, cada fotograma, después del tracker de caras (solo lo barato):
  1. recoge lo que haya terminado ConsentWorker: firmas → la persona más parecida de la lista blanca actual o
     de la galería del gesto (coseno ≥ umbral), y la firma de una cara destapada por el gesto, a la galería;
     palmas; la firma del alta
  2. si el hilo está libre, le da trabajo:
       fotograma clave → SFace en hasta 2 caras (por turnos; primero las ya destapadas por la lista blanca o
       la galería, que hay que confirmar; luego las destapadas por el gesto a las que les faltan firmas;
       luego el resto, si la lista o la galería no están vacías), y la del alta si hay UNA cara de frente y ≥ 80 px
       como mucho cada 3 fotogramas y con alguna cara → MediaPipe (en la GPU, modo VIDEO) sobre el fotograma entero
  3. FaceConsent.update → tracks VISIBLE → tracker.cover(visibles): ni su detección ni su caja se tapan
hilo ConsentWorker: SFace (alignCrop + firma) y MediaPipe, sobre copias hechas antes de pixelar
```

- **Qué es "confirmado"** (para seguir `VISIBLE`): detectado en el último fotograma clave (`misses` < 3 con el flujo, 0 sin él) y seguido sin perderse (`sinceMeasured` = 0). Si no, vuelve a `ANON` y pierde el consentimiento: hay que volver a hacer el gesto o a ser reconocido 4 de 6 veces.
- **Si toca a otra cara**, también: si dos caras se cruzan, el tracker puede intercambiarlas.
- **Gesto** (`FaceConsent`, `ConsentGeometry`, `PalmFinder`):
	- MediaPipe Gesture Recognizer (`gesture_recognizer.task`: detector de manos + clasificador de gestos) sobre el fotograma entero, antes de pixelar, en modo VIDEO.
		- Al principio iba a 320 px y en modo IMAGE, y en el POCO a veces costaba que el gesto contara (2026-12-03). A 320, MediaPipe recortaba la mano de una imagen pequeña para sacar sus puntos, y salían peores. El fotograma entero apenas cuesta más: las palmas se buscan siempre en una copia de 192×192.
		- En modo VIDEO, una mano ya encontrada se sigue con los puntos del resultado anterior en vez de buscarla desde cero, así que se pierde menos.
	- Cuenta "Open_Palm" con puntuación ≥ 0,6. El centro de la palma es la media de la muñeca y los nudillos.
	- "Junto a la cara": hasta 1,5 anchos a cada lado, 1,5 altos por encima y medio alto por debajo. Si una palma cae junto a dos caras, no cuenta para ninguna.
	- **Pero no sobre la cara:** si el centro de la palma cae en la caja de alguna cara, ampliada un 25 % por lado, no cuenta para nadie. Taparse la cara con la mano es el gesto de "no me grabes". Al principio la zona incluía la cara, y en el POCO una mano tapando media cara la destapó (2026-12-03). Tampoco cuenta para la cara de al lado, aunque caiga en su zona.
	- "De frente": ojos casi horizontales (≤ 20°) y nariz casi en su mediatriz (≤ 0,25 de la distancia entre ojos), con los puntos de la última detección de YuNet. El modo clásico (Haar) no da puntos, así que con él no hay gesto ni lista blanca.
	- 3 s seguidos. Si la palma deja de contar más de 1 s, se empieza de cero. Eran 600 ms, pero las manos se buscan cada 150–300 ms y MediaPipe a veces falla una: con dos fallos seguidos, la cuenta "se paraba y volvía a empezar".
		- Con la mano tan cerca, YuNet a veces no ve la cara en un fotograma clave, y la cara queda sin confirmar 3 fotogramas o más. Al principio eso tiraba lo que llevaba la palma, y era otra razón de que costara.
		- Ahora, si el flujo sigue encontrando la cara, la palma sigue contando, pero el gesto solo se da con la cara confirmada: si los 3 s se cumplen sin confirmar, se da al confirmarse.
		- Si ni el flujo la encuentra, la palma no cuenta, pero lo que llevaba aguanta hasta 1 s, como un momento sin palma.
		- Un gesto ya dado sí se pierde en cuanto la cara deja de estar confirmada (fail-closed).
- **Galería del gesto** (`SessionGallery`, 2026-12-03): el consentimiento del gesto se perdía en cuanto la cara dejaba de estar confirmada (al girarla, taparla o salir de plano), y había que repetir el gesto. Ahora quien lo hace queda recordado, solo en memoria:
	- mientras su track está destapado por el gesto, se guardan hasta 5 firmas de SFace de su cara, de frente y con ≥ 300 ms entre ellas;
	- la primera tal cual, y las demás solo si se parecen (coseno ≥ 0,45) a alguna de las que ya tiene: si el tracker saltara a otra cara, la de la otra persona no entra;
	- si vuelve (con el mismo track o con otro), se la reconoce igual que a la lista blanca: 4 de los últimos 6 reconocimientos, con el mismo umbral;
	- ids negativos, para no chocar con los de la lista blanca, y sin reutilizarse;
	- como mucho 20 personas: al llegar, se olvida la más antigua;
	- no se escribe en disco: se pierde al cerrar la app, o con "Olvidar gestos (N)" en el diálogo de la lista blanca, que además vuelve a tapar a quien esté destapado por el gesto.
	- Pasarla a la lista blanca en disco se descartó con el usuario: el gesto no es un alta explícita (principio 6).
- **Lista blanca** (`Whitelist`, `WhitelistStore`, `SFaceEmbedder`, `Enrollment`):
	- **Alta:**
		- botón "Lista blanca" → "Dar de alta" → texto de consentimiento y nombre;
		- después, 5 firmas de la cara, de frente, de ≥ 80 px de ancho, con UNA sola cara en plano y ≥ 300 ms entre ellas, en 20 s como mucho;
		- si aparece otra cara o las firmas no se parecen entre sí (coseno < 0,5), se descartan las reunidas.
		- Solo se guarda si termina bien.
	- **Qué se guarda:** `filesDir/whitelist.bin`, binario: nombre, fecha y firmas (128 floats normalizados). Nunca una foto.
		- Se escribe atómicamente (temporal + renombrar).
		- `allowBackup="false"`: no sale del móvil.
		- Si el fichero está dañado, la lista empieza vacía: no se destapa a nadie.
	- **Borrar:** tocar a la persona en la lista. Se reescribe el fichero sin sus firmas, y sus tracks vuelven a `ANON` en el fotograma siguiente.
	- **Reconocer:**
		- la similitud con una persona es la de su firma más parecida;
		- SFace trabaja sobre el fotograma entero, con la caja y los puntos de YuNet pasados a su escala. Si la detección va a 320 o 480 px, sobre la imagen de detección la cara tendría la mitad o tres cuartos de los píxeles;
		- 4 de los últimos 6 reconocimientos de la misma persona, con el último también.
	- **Umbral 0,45, calibrado con LFW** (`lab/eval/sface_calibration.py`, 2026-12-03).
		- Datos: 3000 parejas de la misma persona y ~303 000 de personas distintas.
		- Distancia simulada: cada foto se reduce hasta que la cara mida 32–80 px, y se vuelve a detectar con YuNet.
		- Caso de la app: alta de cerca, reconocimiento a W px.

		| Umbral | Pasan, de personas distintas (FAR) | Pasan, de la misma (TAR), de 32 a 80 px |
		|---|---|---|
		| 0,363 (opencv_zoo) | 0,08–0,09 % (1 de cada ~1100) | 97–99 % |
		| 0,42 | ~0,01 % (1 de cada 10 000) | 95–97 % |
		| **0,45** | **0,002 % (1 de cada 50 000)** | **92–96 %** |
		| 0,5 (el primero, a ojo) | 0 de 300 000 | 85–91 % |

		- Se elige 0,45 y no 0,42 por margen: LFW son fotos buenas de famosos, y en la calle hay familiares, poca luz y desenfoque.
		- **En LFW, el tamaño de la cara apenas cambia nada**, ni a 32 px. Lo que le costaba al móvil a distancia era sobre todo el umbral y, con la detección reducida, la falta de píxeles.
	- **Coste:** SFace solo si la lista o la galería del gesto no están vacías (o para llenar la galería), solo en fotogramas clave y como mucho en 2 caras. MediaPipe, como mucho 1 de cada 3 fotogramas, solo si hay caras.
- **En un hilo aparte (`ConsentWorker`), y MediaPipe en la GPU.** Al principio iba en el hilo de análisis, y en el POCO "se laguea bastante más": el fotograma clave sumaba YuNet y SFace, y otro de cada tres, MediaPipe. Ahora el hilo de análisis solo recoge resultados, da trabajo si el hilo está libre (como `PlateWorker`) y decide quién se destapa. Una respuesta que tarda solo retrasa que alguien se destape. Si algo falla, se registra y nadie se destapa.
	- MediaPipe se crea en ese mismo hilo, la primera vez que hace falta: con la GPU si arranca, y si no, con la CPU. El overlay dice cuál ("manos: GPU").
	- Las firmas se comparan con la lista blanca en el hilo de análisis, al recogerlas: un borrado cuenta en el fotograma siguiente.
- **Memoria:**
	- los estados de los tracks, los turnos de reconocimiento y a quién de la galería va cada track se recortan a los tracks vivos en cada fotograma;
	- la galería del gesto, como mucho 20 personas × 5 firmas (~50 KB);
	- el Bitmap de MediaPipe se libera tras cada búsqueda;
	- los Mats de SFace se reutilizan.
- **Grabación:** una cara `VISIBLE` sale sin pixelar también en el vídeo. Es lo que se ha consentido.
- **En "Depuración":**
	- caras destapadas en blanco, con el motivo ("destapada (gesto)", "destapada: recordada (gesto)", "destapada: Ana");
	- el progreso de la palma ("palma 1,6/3 s"), y "de lado" si la cara no está de frente (la palma no cuenta);
	- cada mano que ve MediaPipe, en amarillo, con su gesto y su puntuación ("Open_Palm 0,82") y, si es una palma abierta, si cuenta o por qué no ("sobre la cara", "lejos de la cara", "junto a dos caras", "puntuación < 0,60");
	- botón "Consentimiento: sí/no" (con "no", se tapa todo);
	- etapa "cons" y "N destapadas".

### 3.6 Grabación (decidido en el H3)

```
botón Grabar ─► (hilo de análisis) Recorder.start(tamaño del último fotograma)
                  MediaStore: Movies/Outis/outis_AAAAMMDD_HHMMSS.mp4, con IS_PENDING = 1 (oculto)
                  MediaRecorder: VideoSource.SURFACE, MPEG_4 + H.264, sin audio
cada fotograma ─► FrameBitmap ─► pantalla ─► Recorder.draw(el mismo bitmap) ─► EglFrameWriter ─► Surface del codificador
botón Parar / salir de la app / error ─► Recorder.stop ─► IS_PENDING = 0 (aparece en la galería)
```

- **Solo entra en el vídeo lo que ya ha pasado por el pipeline** (principios 3 y 4): el mismo `Bitmap` que va a la pantalla, pintado después de `Pipeline.process`. Si el pipeline falla en un fotograma, ese fotograma no se pinta ni se graba. No se usa `VideoCapture` de CameraX.
- **El overlay de depuración y el indicador de grabación no acaban en el vídeo.** El overlay se pinta solo en el lienzo de la pantalla y el indicador es una vista encima de la `SurfaceView`.
- **Se pinta con EGL + OpenGL ES 2 (`EglFrameWriter`), no con `Surface.lockHardwareCanvas`.**
	- El bitmap se sube como textura y se pinta en un rectángulo.
	- La marca de tiempo se fija con `eglPresentationTimeANDROID`.
	- **Por qué:** en el POCO, el `Canvas` por hardware (hwui) activa las marcas de tiempo de los fotogramas en la `Surface` del codificador. El codificador H.264 del fabricante (proceso `media.codec`, OMX) se cae con SIGBUS en `getFrameTimestamps`, y la app aborta con `DEAD_OBJECT` nada más pulsar "Grabar" (visto el 2026-11-26). EGL directo no hace esa consulta; es como lo hace todo el mundo (Grafika, ScreenRecord).
	- `lockCanvas` por software tampoco vale: la documentación de `MediaCodec` avisa de que puede fallar con la `Surface` de entrada de un codificador.
- **Todo ocurre en el hilo de análisis.** Los botones mandan a ese hilo empezar y parar, que se ejecutan entre fotograma y fotograma. Así, pintar, empezar y parar nunca se pisan, y no hace falta ningún cerrojo. Además, el contexto EGL queda ligado a ese hilo.
- **Ritmo variable.** Cada fotograma lleva la marca de tiempo del momento en que se pinta, así que el vídeo dura lo mismo que la grabación, aunque el pipeline vaya a ~24 fps. `RECORD_FRAME_RATE` es solo orientativo para el codificador.
- **Tamaño:** el del fotograma procesado al empezar a grabar, redondeado a par: 480×640 si el móvil está en vertical y 640×480 si está en horizontal. El vídeo sale derecho sin necesidad de `setOrientationHint`, porque el fotograma ya está derecho (§3.1). Si a mitad de grabación cambia el tamaño (se gira el móvil o se cambia a una cámara que da otro tamaño), se encaja centrado y sin deformar, con bandas negras.
- **Android 10 o superior** (API 29). `MediaStore` con `RELATIVE_PATH` e `IS_PENDING` no necesita permisos. En Android 8 y 9 haría falta `WRITE_EXTERNAL_STORAGE`, y no merece la pena para el POCO, así que en esas versiones no aparece el botón.
- **Si algo falla:**
	- Al empezar: se borra la entrada de `MediaStore` y se avisa.
	- A mitad (falla el codificador o la `Surface`): se para y se guarda lo grabado hasta ese momento.
	- Si no ha llegado ningún fotograma: `MediaRecorder.stop` lanza una excepción y se borra la entrada.
	- Si la app muere a medias, el vídeo queda con `IS_PENDING` y Android lo borra solo pasado un tiempo. En cualquier caso, solo contiene fotogramas anonimizados.
- **Al salir de la app** (`onStop`), se para y se guarda, porque la cámara deja de dar fotogramas.
- **Sin tests JUnit:** todo depende de `MediaRecorder` y `MediaStore`. Se comprueba en el móvil.

### 3.7 Matrículas (H5; rama `matriculas-coches`, 2026-12-03)

```
hilo de análisis, en CADA fotograma:
  gris → PlateTracker.step: cada máscara se mueve con el flujo óptico (Lucas-Kanade) de sus puntos
       → si ha acabado una búsqueda: lo hallado se trae con el flujo desde su fotograma hasta este y se asocia
       → si el hilo de búsqueda está libre y ha descansado PLATE_SEARCH_REST = 5 fotogramas desde la última:
         se le da una copia de este fotograma (sin pixelar)
       → cajas (+ PLATE_ANON_MARGIN) → pixelado
hilo de búsqueda (PlateWorker), ~55 ms en el PC:
  la CNN, una pasada sobre el fotograma (640×480): matrículas (paso 8) + vehículos (paso 16, ≥ 0,3)
  + la CNN en el recorte ampliado ×1,5 de cada vehículo estrecho (< 300 px): sus matrículas pequeñas
  → PlateSearch.combineSingle: matrículas ≥ 0,4 (0,45 en los recortes) dentro de un vehículo (caja +20 %),
    o ≥ 0,5 en cualquier sitio
```

- **Por qué una CNN y no lo clásico:** las candidatas (Sobel + Otsu + morfología) solo encontraban la mitad de las matrículas de UC3M-LP, y el HOG+SVM no tenía un buen punto de trabajo: o 13 falsos positivos por imagen, o se le escapaba un tercio. El HOG+SVM y las candidatas quedan en `lab/` como la parte clásica.
- **La red:** CenterNet sobre MobileNetV3-small preentrenada en ImageNet (torchvision, licencia BSD), con un FPN pequeño de 64 canales y tres cabezas: el heatmap del centro, el tamaño (en log, en unidades de la rejilla) y el desplazamiento dentro de la celda. Normaliza la entrada ella misma, así que recibe RGB en 0–255. Entrenada con UC3M-LP en `lab/train/plate_cnn.py`.
- **Negativos de COCO:** UC3M-LP solo tiene calles con coches. Entrenada solo con eso, la primera versión veía matrículas en cualquier texto o teclado (54 tracks falsos en 20 s, enfocando a una pantalla). Por eso se entrena también con fotos de COCO sin vehículos, con más peso para las que tienen texto (teclados, pantallas, libros). Su objetivo es un heatmap vacío.
- **Solo dentro de vehículos (rama `matriculas-coches`).** Aun con los negativos, en el móvil seguía viendo matrículas donde no había coches. Ahora un falso positivo necesita a la vez un vehículo falso y una matrícula falsa dentro.
	- **Primera versión: NanoDet-Plus de opencv_zoo** para los vehículos, y la CNN en el recorte ampliado ×1,5 de cada uno, más el fotograma entero a 320 px. Tapaba el 94,3 % con 0,035 FP/imagen. Pero en el POCO cada búsqueda tardaba **450–500 ms**: NanoDet (entrada fija de 416×416) costaba más que la CNN, y luego estaban los recortes.
	- **Ahora (v3): la CNN tiene una cabeza de vehículos** (`car_heatmap`, `car_size`, `car_offset`, sobre el paso 16 de la pirámide), así que **una sola pasada** da vehículos y matrículas. En el PC son 43 ms, frente a 141 de NanoDet + recortes.
		- Se entrenó partiendo de la v2, con los vehículos que NanoDet etiquetó en UC3M-LP (el "profesor", `lab/train/label_uc3m_vehicles.py`). Más 204 vehículos inferidos alrededor de matrículas que NanoDet no veía dentro de ningún coche, las fotos de COCO con vehículos (sin aprender matrículas de ellas, porque no están anotadas) y los mismos negativos.
		- **Medido** (`lab/eval/plate_cars_eval.py --single`, 640 px): con vehículo ≥ 0,3, el 92 % de las matrículas de UC3M-LP test caen dentro de un vehículo (NanoDet: 93 %). Tapa el 93,5 % (80 · 99 · 97 · 99 % por anchos) con 0,041 FP/imagen, y en COCO sin vehículos, 0,003.
		- Respecto a NanoDet + recortes, perdía 0,8 puntos, casi todos en matrículas de < 40 px, por no tener los recortes ampliados. A cambio, una pasada 3 veces más rápida y una red menos en el móvil (la APK, 3,8 MB menos). NanoDet queda en `lab/models/`.
		- **En el POCO (2026-12-03):** la búsqueda bajó de 450–500 ms a 140–165 ms. Pero veía peor matrículas pequeñas, como la de un coche de ~180 px de ancho. La cabeza da además cajas de vehículo algo cortas: a veces la matrícula se le salía.
		- **Arreglo, con la misma red:**
			- los vehículos estrechos (< `VEHICLE_CROP_MAX_WIDTH` = 300 px) se recortan con un 20 % de margen y se amplían ×1,5 para buscar sus matrículas, con umbral 0,45;
			- "dentro del vehículo" se mira con su caja ampliada un 20 % (`VEHICLE_GATE_MARGIN`).
		- **Medido:** tapa el **96,3 %** (90 · 99 · 98 · 99), más que NanoDet + recortes (94,3 %), con 0,063 FP/imagen en la calle (antes 0,041; con NanoDet, 0,035) y 0,003 en COCO. La búsqueda cuesta 36 + 18 ms en el PC, frente a ~100 con NanoDet.
	- **Coches muy cercanos:** no se ven enteros, así que puede que no salgan como vehículo. Por eso una matrícula con puntuación ≥ 0,5 cuenta en cualquier sitio. El texto y los teclados no pasaban de 0,45.
	- **Sin "zona probable" (quitada el 2026-12-03, con el usuario).** Se tapaba la franja de la matrícula de todo vehículo cercano en el que no se encontraba. En el móvil salía enorme (también en coches de lado, sin matrícula visible) y se deslizaba por la carrocería, que tiene poca textura para el flujo. En `lab/` no tapaba ninguna matrícula más. Lo que quería cubrir, una matrícula movida un momento, ya lo cubren el flujo y los fallos de búsqueda que aguanta cada track.
	- **Umbral de una matrícula dentro de un vehículo: `PLATE_IN_CAR_THRESHOLD` = 0,4** (el de la CNN sola es 0,3). Los falsos positivos que quedaban en el móvil eran texto en coches cercanos. Con 0,4 bajaban a la mitad, perdiendo solo matrículas de < 40 px, que no se pueden leer.
- **En un hilo aparte (`PlateWorker`).** Aun siendo una pasada, en el móvil tarda varias veces lo que en el PC, así que no puede frenar el fotograma.
	- El hilo de análisis le da un fotograma cuando está libre y recoge el resultado cuando acaba. Nadie espera a nadie.
	- **Descanso de `PLATE_SEARCH_REST` = 5 fotogramas entre búsquedas** (decidido con el usuario). Con NanoDet, buscando sin parar, el hilo ocupaba la CPU que necesitan las caras y la app bajaba a 10–12 fps en el POCO. Las matrículas importan menos que las caras: es razonable que se busquen menos.
	- No se le da un fotograma nuevo mientras haya un resultado sin recoger, porque el gris del fotograma buscado (`searchedGray`) es el que sirve para traer ese resultado al presente.
	- La copia del fotograma se hace **antes** de pixelar las caras, y solo vive en memoria (principio 4).
- **Seguimiento con flujo óptico en cada fotograma (`PlateTracker` + `LkFlow`).** Las matrículas son rígidas, planas y con mucha textura, justo lo que necesita Lucas-Kanade (no como las caras con la NCC).
	- Cada track sigue hasta `FLOW_MAX_POINTS` esquinas (`goodFeaturesToTrack`) dentro de su caja. Su caja se mueve con la mediana de sus desplazamientos y escala con la mediana de cómo cambian las distancias entre parejas de puntos (acotada a ×1,15 por fotograma).
	- **Comprobación de ida y vuelta:** cada punto se sigue hacia delante y de vuelta, y si no vuelve a menos de 1,5 px de donde salió, se tira. Así se descartan los que se enganchan al fondo.
	- Todas las matrículas, en una sola llamada al flujo por fotograma (`PointFlow.trackAll`), como las caras (§3.5d).
	- **Una búsqueda llega con retraso:** es de un fotograma anterior. Sus cajas se traen hasta el actual con el mismo flujo, desde el gris de aquel fotograma. Después se asocian a los tracks por IoU.
	- **Fail-closed:**
		- sin flujo, la máscara se queda y crece un 10 % por fotograma (hasta +60 %), y el track se borra tras 15 fotogramas;
		- si una búsqueda no vuelve a encontrar una matrícula, el track aguanta 2 búsquedas más;
		- si una detección no se puede traer al presente, se tapa con un 30 % de margen extra.
	- Las matrículas nunca pasan a `VISIBLE`.
- **Latencia:** una matrícula que entra en plano se tapa cuando acaba la primera búsqueda que la ve: en el peor caso, una búsqueda entera más el descanso (5 fotogramas) más la búsqueda que la encuentra. Es la contrapartida de no buscar en cada fotograma.
- **Fail-closed:** si una búsqueda falla (por ejemplo, una salida de la red con forma inesperada), el `Pipeline` no pinta fotogramas hasta que otra búsqueda vaya bien.
- **Si falta el modelo de la CNN** (`assets/models/plate_cnn.onnx` no va en git), o es uno sin cabeza de vehículos (la v2), la app arranca solo con caras y avisa con un toast.
- **En "Depuración":**
	- recuadros magenta (matrículas, "sin flujo n" si se ha perdido) y azules (vehículos de la cabeza de vehículos en la última búsqueda, donde estaban en su fotograma);
	- botón "Matrículas: sí/no";
	- la etapa "mat" mide lo que cuesta en el hilo de análisis (gris + flujo + asociación), y la línea de matrículas, lo que tardó la última búsqueda en su hilo.

---

## 4. `lab/`

```
lab/anon/      config.py  boxes.py  pixelate.py  haar.py  nms.py  ncc.py  orb_homography.py
               filters.py  threshold.py  morphology.py  components.py  plates.py  hog.py  centernet.py
               nanodet.py  plate_search.py  …  (primitivas propias)
lab/train/     prepare_uc3m_lp.py (zip de UC3M-LP → data/uc3m-lp/)
               prepare_coco_negatives.py (COCO → data/coco-neg/ sin vehículos y data/coco-cars/ con ellos)
               label_uc3m_vehicles.py (NanoDet etiqueta los vehículos de UC3M-LP)
               train_plate_svm.py  plate_cnn.py (PyTorch: matrículas + vehículos)  train_face_svm.py
lab/eval/      plate_recall.py (recall de las candidatas a matrícula), plate_detect.py (HOG+SVM en test),
               plate_cnn_eval.py (CNN en test, con OpenCV DNN como la app),
               plate_cars_eval.py (vehículos → matrículas: con NanoDet y con una sola red, como la app)
lab/models/    nanodet.onnx + su licencia (de opencv_zoo, en git): el profesor de la cabeza de vehículos
lab/export/    export_models.py  export_plate_cnn.py (→ ONNX, comprobando que OpenCV DNN = PyTorch)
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

**`plate_cnn.onnx`** (la CNN de matrículas y vehículos, §3.7; opset 17, exportada con el exportador clásico de PyTorch):
- Entrada `image`: 1 × 3 × alto × ancho, RGB en 0–255 (float). Alto y ancho, libres pero múltiplos de 32.
- Salidas de matrículas, en una rejilla de paso 8 (`PLATE_CNN_STRIDE`):
	- `heatmap` (1 × 1 × h × w): probabilidad de que el centro de una matrícula caiga en esa celda;
	- `size` (1 × 2 × h × w): log del ancho y del alto, en celdas;
	- `offset` (1 × 2 × h × w): posición del centro dentro de la celda.
- Salidas de vehículos, iguales pero en una rejilla de paso 16 (`VEHICLE_CNN_STRIDE`): `car_heatmap`, `car_size` y `car_offset`. La v2 (solo matrículas) no las tiene, y la app la rechaza.
- Caja = centro (celda + offset) · paso, lados exp(size) · paso. Se decodifica igual en `lab/anon/centernet.py` y en `CenterNet.kt` (caso compartido en los tests).
- Al exportar se comprueba que OpenCV DNN da lo mismo que PyTorch, en apaisado y en vertical.

### Modelos de terceros (en git, en `assets/`)

- `yunet.onnx`: `face_detection_yunet_2023mar.onnx` de opencv_zoo, con licencia MIT (en `yunet_LICENSE.txt`).
	- 232 589 bytes; sha256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
	- `lab/` usa este mismo fichero (`config.YUNET_MODEL`).
- En `lab/models/` (no van en la app): `nanodet.onnx`, que es `object_detection_nanodet_2022nov.onnx` de opencv_zoo (NanoDet-Plus-m-1.5x-416, entrenado con COCO), con licencia Apache 2.0 (en `nanodet_LICENSE.txt`). Etiqueta los vehículos de UC3M-LP para entrenar la cabeza de vehículos de la CNN (§3.7).
	- 3 800 954 bytes; sha256 `4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186` (el del puntero de Git LFS de opencv_zoo).
- `cascades/*.xml`: las cascadas Haar de OpenCV, copiadas de `opencv-python` 4.14 (`cv2.data.haarcascades`). Licencia Intel (tipo BSD), dentro del propio XML. `lab/` usa estos mismos ficheros (`config.HAAR_FRONTAL` y `config.HAAR_PROFILE`).
	- `haarcascade_frontalface_default.xml`: 930 127 bytes; sha256 `0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0`.
	- `haarcascade_profileface.xml`: 828 514 bytes; sha256 `b39a4a3be45539db146a7fc1d3e761a292c196eb88421185e6a615b3055e612d`.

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
| R7 | Matrículas pequeñas a la resolución de detección | La CNN mira el recorte de cada vehículo ampliado ×1,5: tapa el 93 % de las de < 40 px de ancho. A ese tamaño apenas se leen; si el coche se acerca, crecen. |
| R12 | La búsqueda de matrículas es lenta en el móvil (con NanoDet + recortes, 450–500 ms) | Una sola red para vehículos y matrículas (~45 ms en el PC). Va en su propio hilo, con descanso entre búsquedas, y no frena el fotograma. Entre búsquedas, el flujo óptico mueve las máscaras. Cuanto más lenta, más tarda en taparse una matrícula que entra en plano. Lo siguiente: cuantizar a int8 o usar el acelerador del móvil (al final). |
| R13 | El flujo óptico se engancha al fondo (una máscara "fantasma" que se queda donde no hay nada) | Comprobación de ida y vuelta por punto, mediana de desplazamientos, y cada búsqueda corrige o borra los tracks (2 búsquedas sin encontrarla). |
| R8 | La homografía supone una escena plana o que la cámara solo gira | El NCC corrige en una ventana de 2×. |
| R9 | Salto de identidad del tracker estando en `VISIBLE` | Si se solapa con otro track, vuelve a `ANON` (§2). |
| R10 | El pixelado con bloques medianos se puede revertir en parte con redes (McPherson, Shokri y Shmatikov, 2016) | Pocos bloques por lado. Valorar una opción de relleno sólido. |
| R11 | Xiaomi (MIUI/HyperOS) mata los procesos en segundo plano y bloquea instalar por USB | La app solo trabaja en primer plano. Para `adb install`, activar "Instalar vía USB" en las opciones de desarrollador. |
