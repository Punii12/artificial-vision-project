# CLAUDE.md — Outis: anonimizador en vivo de caras y matrículas (Android)

Proyecto personal (hobby), inspirado en un proyecto de Visión Artificial de 3.º de Ing. Informática. No se evalúa ni se entrega, así que las reglas de este fichero se pueden cambiar si hay un motivo; si quieres saltarte una, pregunta antes.

**Producto:** **Outis** (Οὖτις, "Nadie"), una app Android que anonimiza en tiempo real las caras y las matrículas que capta la cámara del móvil, y que permite grabar el resultado. El móvil de pruebas es un POCO X5 Pro 5G (Snapdragon 778G).

**Enfoque:**
- Por defecto, la app usa el detector más fiable disponible: **YuNet**, una CNN accesible desde OpenCV con `FaceDetectorYN`. La seguridad del producto no depende de los métodos clásicos.
- Los métodos del temario (Viola-Jones, HOG+SVM, NCC, ORB+RANSAC, morfología, LBP…) son **miniproyectos para aprender**:
	1. se implementan desde cero en `lab/` con NumPy;
	2. se comprueba que dan lo mismo que OpenCV;
	3. se enchufan en la app como **modo alternativo**, para compararlos en directo con YuNet y ver dónde se quedan cortos.

**Para más adelante (opcional; puede que se descarte):**
- consentimiento con el gesto de la palma abierta (MediaPipe);
- lista blanca con reconocimiento facial (SFace).

---

## 1. Principios (no negociables)

1. **Anonimizar por defecto (fail-closed).** Toda cara o matrícula detectada se tapa, salvo que haya una confirmación positiva de consentimiento. Ante cualquier duda (track perdido, similitud baja…), se tapa.
2. **El recall manda.** Una cara sin tapar en un solo fotograma ya es una fuga. Preferimos falsos positivos a falsos negativos.
3. **Solo se muestra y se graba lo que ya está procesado.**
	- La pantalla y la grabación reciben únicamente fotogramas que han pasado por el pipeline.
	- No se usan los casos de uso `Preview` ni `VideoCapture` de CameraX.
	- Si el pipeline falla en un fotograma, ese fotograma no se muestra.
4. **El vídeo original sin anonimizar nunca se escribe a disco.**
5. **Anonimización irreversible.**
	- Se pixela con la media por bloques (box filter, tema 2).
	- El tamaño se fija en **pocos bloques por lado** (≈ 6–8), no en píxeles, para que las caras pequeñas no queden con bloques diminutos.
	- Además, ningún bloque mide menos de `PIXELATE_MIN_BLOCK_PX` (≈ 8 px a 640×480). Una cara lejana queda así con menos bloques y más gruesos: con 8 bloques de 3 px, apenas se distinguía de la cara sin tapar.
	- No se usa un desenfoque gaussiano suave, porque se puede invertir en parte por deconvolución.
6. **Nada de biometría persistente sin permiso.** Cuando existan, la galería del gesto vive solo en memoria y la lista blanca solo guarda a quien se haya dado de alta explícitamente, en el almacenamiento interno de la app.
7. **En reconocimiento, el error grave es el falso positivo** (cuando exista). Destapar a un desconocido porque "se parece" a alguien es una fuga, así que el umbral se fija para un FAR muy bajo.

---

## 2. Plataforma y flujo de trabajo

| Parte | Tecnología | Para qué |
|---|---|---|
| **`android/`** | Kotlin, AGP 9 (Kotlin integrado), CameraX (`ImageAnalysis`), OpenCV **4.14** para Android (Maven Central), Views + `SurfaceView` | El producto. Es el **único pipeline completo**. |
| **`lab/`** | Python 3.13, NumPy, OpenCV, scikit-image, scikit-learn, PyTorch (CPU, solo para la CNN de matrículas), pytest, notebooks | Implementar los métodos clásicos desde cero, entrenar los SVM y la CNN de matrículas, y probar ideas rápido en el PC (YuNet funciona igual en Python). |

- **Un solo pipeline.** Vive en la app; `lab/` no lo duplica.
- **De `lab/` a la app:** `lab/export/` escribe los modelos entrenados en `models/` y se copian a `assets/models/`. Cada fichero lleva dentro sus parámetros (por ejemplo, la geometría del HOG), así que no se duplican a mano.
- **(Opcional) De la app a `lab/`:** un modo "procesar vídeo" que guarda en un JSON las cajas tapadas en cada fotograma, para medir fugas en el PC (§7).
- **Misma versión de OpenCV en los dos lados:** 4.14 (`android/gradle/libs.versions.toml` y `lab/requirements.txt`; lo comprueba un test).
	- No pasar a 5.x: en OpenCV 5, `CascadeClassifier` y `HOGDescriptor` salieron del módulo principal.
- **Compilar desde la terminal:** `JAVA_HOME` del sistema apunta a un JDK 8, así que se usa el de Android Studio solo para el comando: `JAVA_HOME="$LOCALAPPDATA/Programs/Android Studio/jbr" ./gradlew …`, dentro de `android/`.
- **Rendimiento objetivo:** ≥ 30 fps a 640×480 en el POCO X5 Pro (mínimo aceptable: 15 fps).
- **Resolución de detección:** reducida (320×240 por defecto, configurable). Las cajas se reescalan a la resolución de salida.

---

## 3. Pipeline por fotograma

```
CameraX ImageAnalysis (YUV 640×480, KEEP_ONLY_LATEST)
  └─► rotar/espejar → RGBA (salida) + BGR reducido (detección)
        ├─► caras, cada 3 fotogramas: YuNet (por defecto) | modo clásico: Haar ∪ HOG+SVM propio;
        │   entre medias, flujo óptico (Lucas-Kanade) sobre cada cara
        └─► matrículas, en otro hilo: CNN propia (vehículos + matrículas en una pasada); entre búsquedas, flujo óptico
  ▼
[tracker] v1: asociación por IoU + persistencia fail-closed a velocidad constante
          v2: + relocalización por NCC              (temas 5, 6)
          v3: + predicción con homografía ORB+RANSAC (tema 6)
  ▼
qué se tapa = detecciones del fotograma ∪ tracks que no estén en VISIBLE (incluidos los perdidos con edad ≤ MAX_AGE)
  ▼
pixelado por bloques + margen ─► pantalla (SurfaceView) y, si se graba, MediaRecorder (Surface)
```

Todo ocurre en el mismo sistema de coordenadas: se rota **antes** de detectar. Entre la detección y el dibujo solo hay un cambio de escala.

---

## 4. Módulos y relación con el temario

| Módulo | En la app por defecto | Miniproyecto clásico (`lab/` → modo alternativo) | Tema |
|---|---|---|---|
| Detección de caras | **YuNet** | Viola-Jones (cascadas Haar frontal + perfil + perfil espejado) ∪ HOG+SVM propio, con NMS | 8, 5 |
| Seguimiento | IoU + persistencia | NCC (`matchTemplate`); homografía con ORB+RANSAC | 5, 6 |
| Matrículas | CNN pequeña propia (CenterNet, entrenada en `lab/`) que da vehículos y matrículas, seguidas con flujo óptico | Sobel x + Otsu + cierre + relación de aspecto → HOG+SVM (solo en `lab/`: no llegaba) | 2–5 |
| Anonimización | Pixelado por bloques | El mismo pixelado, en NumPy | 2 |
| Gesto (opcional) | MediaPipe Gesture Recognizer (`Open_Palm`) | Piel en YCrCb o con K-means + HOG+SVM | 4, 5 |
| Lista blanca (opcional) | SFace (alineada con los puntos de YuNet) | LBPH y Eigenfaces, para comparar | 7, 9 |

---

## 5. Detalles por módulo

### 5.1 Caras (interfaz `FaceDetector`)
- **YuNet:**
	- `FaceDetectorYN` con el modelo `face_detection_yunet_2023mar.onnx` de opencv_zoo.
	- La entrada es BGR a la resolución de detección (`setInputSize`).
	- Devuelve, por cada cara, la caja, 5 puntos (ojos, nariz y comisuras de la boca) y una puntuación.
	- El umbral de puntuación va **bajo** para priorizar el recall. Se calibra con datos, partiendo de ~0,5 (los ejemplos de OpenCV usan 0,9). NMS con IoU 0,3.
- **Se detecta cada 3 fotogramas, y entre medias cada cara se sigue con flujo óptico** (decidido con el usuario el 2026-12-03, rama `caras-flujo`). Antes se detectaba en cada fotograma, pero YuNet a 640 px se comía el 85 % del tiempo (~14 fps en el POCO).
	- **El precio:** una cara que entra en plano puede tardar hasta 2 fotogramas en taparse.
	- **Fail-closed:** si el flujo de alguna cara falla, se detecta en el fotograma siguiente sin esperar.
	- Desde "Depuración" se puede volver a detectar en cada fotograma, para comparar.
	- Detectar con menos frecuencia todavía, o saltarse fotogramas de otra forma, solo preguntando antes.
- **Modo clásico** (es una demostración; en la interfaz se indica que deja escapar más caras):
	- Cascadas Haar frontal y de perfil, y la de perfil también sobre la imagen espejada, porque solo detecta un lado. `scaleFactor` 1,1–1,2 y `minNeighbors` 2–3.
	- ∪ HOG+SVM propio: ventana de 64×64, celdas de 8×8, bloques de 2×2 y 9 bins, con *hard negative mining*. Se exporta como `[w…, b]` para `HOGDescriptor.setSVMDetector`.
	- NMS con IoU 0,3 sobre la unión.
- **Margen:** antes de pixelar, la caja se amplía `ANON_MARGIN` (≈ 0,15 de su tamaño por lado). Con 0,25, de cerca tapaba casi toda la pantalla.

### 5.2 Tracker
- **v1:**
	- Las detecciones se asocian a los tracks por IoU, de forma greedy.
	- Un track que no se detecta sigue tapado durante `MAX_AGE` (5 fotogramas, ≈ 0,2 s). Mientras tanto, su caja se mueve a la velocidad estimada de la cara y no cambia de tamaño. Pasado ese tiempo, se borra.
- **v2 (NCC):**
	- Cada track guarda una plantilla en gris.
	- Se busca en una ventana de 2× el tamaño alrededor de la predicción.
	- Se acepta si NCC ≥ 0,5. La plantilla se actualiza cada pocos fotogramas, y solo con detecciones de YuNet, para que no derive.
	- Mientras la NCC encuentre la cara, el track sigue vivo hasta `TRACK_NCC_MAX_AGE` (24 fotogramas, ≈ 1 s) sin YuNet. Si deja de encontrarla, se borra a los `MAX_AGE` como en el v1 (decidido con el usuario el 2026-12-02).
	- **Apagado por defecto** (`TRACK_USE_NCC`). Al probarlo, la máscara seguía a otros objetos cuando la cara desaparecía. Se puede encender desde "Depuración" para compararlo.
- **Flujo óptico (por defecto, rama `caras-flujo`):**
	- Cada track sigue hasta 20 esquinas dentro de su caja con Lucas-Kanade, con comprobación de ida y vuelta. Es la misma pieza que las matrículas.
	- Mueve las caras en los fotogramas sin detector, y también las que el detector pierde.
	- Aguanta `FACE_FLOW_MAX_MISSES` (6) fotogramas sin detección, es decir, una detección fallida. Mucho menos que la NCC, para evitar máscaras "fantasma".
	- Sustituye a la NCC (que sigue disponible con el flujo apagado).
- **v3 (homografía):**
	- ORB + RANSAC entre fotogramas consecutivos, usando solo puntos fuera de las cajas.
	- El centro del track se predice con H_t. Si hay pocos inliers, se usa la identidad.
	- Apagado por defecto (`TRACK_USE_CAMERA_MOTION`) hasta probarlo; independiente de la NCC.
- La lógica del tracker (asociación, estados, edades, márgenes) se escribe en **Kotlin puro, sin tipos de OpenCV**, para poder testearla con JUnit en el PC.

### 5.3 Matrículas
- **En la app (decidido en el H5, 2026-12-03): una CNN pequeña propia.** Es un CenterNet sobre MobileNetV3-small, entrenado con UC3M-LP y con negativos de COCO (fotos sin vehículos) en `lab/`, y exportado a ONNX para OpenCV DNN.
- **Solo dentro de vehículos (rama `matriculas-coches`, 2026-12-03):** la CNN tiene también una cabeza de vehículos (entrenada con NanoDet de profesor), y una matrícula solo cuenta si cae dentro de un vehículo, o en cualquier sitio si es muy segura (coches tan cerca que no se ven enteros). Una pasada sobre el fotograma, más otra en el recorte ampliado de cada vehículo estrecho (sus matrículas son pequeñas): la mitad de tiempo que NanoDet + recortes. En UC3M-LP test tapa el 96,3 % con 0,06 FP/imagen, y en fotos sin vehículos, 0,003.
- **En un hilo aparte, con flujo óptico:** la búsqueda no frena el fotograma, y empieza como mucho cada 5 fotogramas (las matrículas importan menos que las caras). En cada fotograma, Lucas-Kanade mueve cada máscara con los puntos de su matrícula. Detalle en `docs/ARCHITECTURE.md` §3.7.
- **Lo clásico, como miniproyecto en `lab/`** (no llegaba: ver `docs/TASKS.md`, H5):
	- **Candidatas:**
		1. Sobel en x (los caracteres tienen muchos bordes verticales).
		2. Umbral de Otsu.
		3. Cierre morfológico con un elemento rectangular ancho.
		4. Contornos filtrados por relación de aspecto (≈ 3–6:1) y por área.
	- **Verificación:** HOG+SVM con una ventana de **112×24**. Su proporción (4,67:1) se acerca a la de la matrícula UE. 94×20 no vale en `HOGDescriptor` con celdas de 8.
	- El recall de las candidatas se mide por separado: si la matrícula no sale como candidata, el SVM no puede arreglarlo.
- Las matrículas nunca pasan a `VISIBLE`.

### 5.4 Gesto y lista blanca (rama `consentimiento`, 2026-12-03; detalle en `docs/ARCHITECTURE.md` §3.8)
- Cada track de cara tiene un estado: `ANON` o `VISIBLE`. Todo track nuevo empieza en `ANON`.
- Vuelve a `ANON`, perdiendo el consentimiento (hay que volver a darlo o a ser reconocido):
	- si su caja toca la de otro track: así se evita destapar a otra persona si el tracker salta de cara;
	- si deja de estar **confirmado**: no lo vio el detector en el último fotograma clave, o va a velocidad constante porque el flujo lo ha perdido.
- **Gesto:**
	- Palma abierta (MediaPipe) junto a la cara (a su lado o por encima) durante ≥ 3 s **y** cara de frente según los puntos de YuNet, en el mismo track. Si la palma está cerca de dos caras, no hay consentimiento.
	- Una palma **sobre** una cara no cuenta para nadie: taparse la cara con la mano es el gesto de "no me grabes". Al principio contaba, y en el POCO una mano tapando media cara la destapó (2026-12-03).
	- El consentimiento va ligado al track. Además, quien hace el gesto queda en la **galería del gesto, solo en memoria** (decidido con el usuario el 2026-12-03: repetir el gesto cada vez que la cara se pierde un momento molestaba).
		- Se guardan hasta 5 firmas de SFace de su cara mientras está destapada por el gesto. Si sale de plano y vuelve, se la reconoce como a la lista blanca, sin repetir el gesto.
		- No se escribe nada en disco. Se pierde al cerrar la app o con "Olvidar gestos" (en la lista blanca).
		- Pasar del gesto a la lista blanca en disco se descartó: el gesto no es un alta explícita (principio 6).
- **Lista blanca:**
	- Alta desde la app, con consentimiento explícito (texto y nombre) y opción de borrar a la persona.
	- Se guardan solo 5 firmas de SFace (128 números cada una; nunca una foto), en el almacenamiento interno, sin copias de seguridad.
	- SFace sobre el recorte alineado con los puntos de YuNet, en el fotograma entero (no en la imagen de detección reducida).
	- Umbral de coseno **0,45, calibrado con LFW** (`lab/eval/sface_calibration.py`): pasa el 0,002 % de las parejas de personas distintas (1 de cada 50 000) y el 92–96 % de las de la misma, con la cara de 32 a 80 px. El 0,363 de opencv_zoo deja pasar el 0,1 %.
	- Histéresis: se pasa a `VISIBLE` con ≥ 4 de los últimos 6 reconocimientos de la misma persona (y el último también), y se vuelve a `ANON` en cuanto uno falla.

---

## 6. Estructura del repo

```
android/                          # proyecto de Android Studio (Kotlin, Gradle con KTS); paquete dev.outis
  app/src/main/java/dev/outis/    camera/ detect/ geom/ track/ anonymize/ render/ record/ ui/  Pipeline.kt  Config.kt
  app/src/main/assets/            yunet.onnx, cascades/*.xml, models/ (exportados desde lab/, fuera de git)
lab/
  anon/        # implementaciones propias en NumPy (pixelate, nms, hog, ncc, …) + config.py
  train/       # train_face_svm.py, train_plate_svm.py
  eval/        # (opcional) annotate.py, leak_rate.py
  export/      # export_models.py → models/
  explore/     # scripts rápidos en el PC (por ejemplo, YuNet con la webcam)
  notebooks/
  tests/
docs/          # TASKS.md, ARCHITECTURE.md
models/  data/ # fuera de git
```

---

## 7. Medición (opcional)

No es un objetivo del proyecto. Para comparar, basta con el interruptor de modo en la app y el overlay de fps.

Si algún día apetece medir:
- **Tasa de fugas:** el porcentaje de fotogramas con alguna cara cuya caja anotada no queda tapada al menos en un 90 %.
	- Se obtiene grabando vídeos propios, anotándolos y pasándolos por el modo "procesar vídeo" de la app.
	- Permite comparar el modo clásico con YuNet, y el tracker v1 con v2 y v3.

---

## 8. Hitos

El detalle está en `docs/TASKS.md`.

0. Entorno y esqueleto.
1. App: cámara → YuNet en cada fotograma → pixelado → pantalla (solo fotogramas procesados).
2. Tracker v1 (persistencia fail-closed).
3. Grabación del resultado.
4. Miniproyectos clásicos de caras: Viola-Jones, HOG+SVM propio (modo clásico), NCC (tracker v2) y homografía (tracker v3).
5. Matrículas.
6. (Opcional) Gesto con MediaPipe (rama `consentimiento`).
7. (Opcional) Lista blanca con SFace (rama `consentimiento`).
8. (Opcional) Medición de fugas.

---

## 9. Reglas para Claude Code

- **En `lab/`:** los algoritmos del temario los implementamos nosotros en NumPy, porque es la parte de aprender. OpenCV y scikit-image se usan solo para dos cosas:
	- verificar que nuestro resultado coincide;
	- lo que no es objeto del proyecto (lectura de vídeo, ORB, RANSAC, YuNet).
- **En `android/`:** Kotlin. Se puede usar OpenCV nativo si carga **nuestros** modelos o si es la operación estándar equivalente (`matchTemplate`, `HOGDescriptor`, `findHomography`). En el código se documenta a qué función de `lab/` equivale.
- **Parámetros:** los de la app van en `Config.kt` y los de `lab/` en `lab/anon/config.py`. Nada de números mágicos. Lo que comparten (geometría del HOG, ventanas, umbrales calibrados) viaja dentro del fichero de modelo exportado, no se copia a mano.
- **Antes de dar una tarea por acabada:**
	- si se ha tocado `lab/`, ejecutar `pytest`;
	- si se ha tocado `android/`, ejecutar `gradlew testDebugUnitTest assembleDebug`.
- **Nunca relajar un principio de la §1** para ganar fps o comodidad. Si hay conflicto, preguntar.
- **No descargar** datasets ni modelos sin avisar antes.
- **Git:**
	- Nunca subir `models/`, `data/`, vídeos, ni nada con caras o matrículas reales. Eso incluye las salidas de los notebooks.
	- Sí pueden ir a git los modelos de terceros con licencia permisiva y sin datos personales (YuNet, las cascadas Haar).
- **No hacer commits.** No ejecutar `git commit` ni `git push`: el usuario hace los commits con sus propios mensajes. Al acabar un bloque de trabajo, resumir qué ficheros han cambiado.
- **Tags de hito: lo único de git que hace Claude.** Cuando el usuario pida empezar un hito nuevo:
	1. Comprobar con `git status` que no hay cambios sin commitear, incluidos los ficheros sin seguimiento.
	2. Si está limpio, crear un tag anotado del hito anterior sobre `HEAD`: `git tag -a hN -m "Hito N: <título del hito>"`.
	3. Si no está limpio, no crear el tag: avisar de qué falta por commitear y esperar.
	4. Si en `docs/TASKS.md` quedan tareas sin marcar del hito anterior, avisar antes de crear el tag.
	- El tag se crea solo en local; no hacer `git push`.
	- No se crea tag al empezar el hito 0, ni se sobrescribe un tag que ya exista.
	- Solo se etiquetan hitos completos (`h0`, `h1`…), no los subapartados (4a, 4b…).

---

## 10. Documentos de trabajo

- `README.md`: para personas que llegan al repo. Qué es Outis y cómo compilar la app y usar `lab/`. Mantenerlo al día si cambian los comandos, las versiones o los requisitos.

- `docs/TASKS.md`: plan por hitos, decisiones pendientes y criterio de "hecho" de cada tarea. Marcar las tareas al acabarlas.
- `docs/ARCHITECTURE.md`: cómo encajan `lab/` y `android/`, qué se tapa en cada fotograma, estructura de la app, formatos de intercambio y riesgos técnicos.
