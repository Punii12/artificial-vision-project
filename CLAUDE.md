# CLAUDE.md — Anonimizador en vivo de caras y matrículas (Android)

Proyecto de Visión Artificial (3.º Ing. Informática). **App Android** que anonimiza en tiempo real las caras y las matrículas que capta la cámara del móvil.

Las personas que dan su consentimiento pueden salir sin anonimizar de dos maneras:
- están en una **lista blanca** (reconocimiento facial);
- hacen un **gesto**: mano abierta mirando a la cámara unos 3 s. A partir de ese momento quedan registradas como visibles durante el resto de la grabación.

**Objetivo académico:** demostrar que los conceptos del temario (filtros, segmentación, HOG, template matching, features locales, Viola-Jones, Eigenfaces, LBP) bastan para construir un producto real, y **medir dónde no llegan**. Por eso el pipeline principal se construye con métodos del temario implementados por nosotros. Un detector CNN (YuNet) se usa como **referencia de comparación** y como modo opcional, enlazado con el tema de CNNs.

---

## 1. Principios (no negociables)

1. **Anonimizar por defecto (fail-closed).** Toda cara o matrícula detectada se tapa salvo confirmación positiva de consentimiento. Ante cualquier duda (track perdido, similitud baja), se tapa.
2. **El recall manda.** Una cara sin tapar en un solo fotograma es una fuga. Preferimos falsos positivos a falsos negativos.
3. **En reconocimiento, el error grave es el falso positivo.** Destapar a un desconocido porque "se parece" a alguien de la lista blanca es una fuga. El umbral se fija para un FAR muy bajo.
4. **Anonimización irreversible.** Pixelado con bloques grandes, que es una media por bloques (box filter, tema 2). No se usa un desenfoque gaussiano suave, porque se puede invertir parcialmente por deconvolución.
5. **Nada de biometría persistente sin permiso.** La galería del gesto vive en memoria y se borra al acabar la sesión. La lista blanca solo guarda a quien se ha dado de alta explícitamente, y solo en el almacenamiento interno de la app.
6. **El vídeo original sin anonimizar nunca se escribe a disco.**

---

## 2. Plataforma y flujo de trabajo

El proyecto tiene dos partes:

| Parte | Tecnología | Para qué |
|---|---|---|
| **`lab/`** (Python) | Python 3.11, NumPy, OpenCV, scikit-image, scikit-learn, notebooks | Implementar los algoritmos desde cero como en clase, entrenar (SVM, Eigenfaces, LBPH), calibrar umbrales y **evaluar** con vídeos grabados con el móvil |
| **`android/`** (app) | Java, CameraX, **OpenCV Android SDK** (≥ 4.8) | Ejecutar el pipeline en el móvil en tiempo real |

- **Cómo se pasa de `lab/` a la app:** en `lab/` se entrena y se exportan los modelos a `models/`: los pesos del SVM, la base de Eigenfaces, la media y los umbrales. La app los carga desde `assets/`.
- En Android, cada algoritmo se implementa de una de dos maneras:
	- **con OpenCV nativo, cargando nuestros pesos**, cuando hay un equivalente directo. Por ejemplo, `HOGDescriptor.setSVMDetector(pesos_de_nuestro_SVM)` o `Imgproc.matchTemplate`;
	- **en Java**, cuando son operaciones simples: la proyección de Eigenfaces es un producto matriz-vector, y los histogramas LBP son bucles.
- **Rendimiento objetivo:** ≥ 15 fps a 640×480 en el móvil.
- **Resolución de trabajo:** la detección se hace a resolución reducida (por ejemplo, 320×240) y las cajas se reescalan.

---

## 3. Pipeline por fotograma

```
frame (CameraX) ─► gris + reducción
      │
      ├─► [ORB + RANSAC → homografía H_t]                 (tema 6)   movimiento de la cámara
      ├─► [detección de caras, cada N frames]             (temas 8 y 5)
      │       Viola-Jones frontal + perfil (y perfil espejado) ∪ HOG+SVM propio
      ├─► [detección de matrículas, cada M frames]        (temas 2–5)
      │       candidatas por bordes + morfología → verificación HOG+SVM
      ▼
[tracker]  predicción con H_t + seguimiento por NCC (template matching)   (temas 5 y 6)
      │
      ├─► [reconocimiento por track: alineación por los ojos → LBPH / Eigenfaces]   (temas 7, 8 y 9)
      ├─► [gesto: segmentación de piel → HOG+SVM "palma abierta"]                   (temas 4 y 5)
      ▼
estado del track ANON | VISIBLE ─► [pixelado por bloques + margen] ─► pantalla / grabación
```

---

## 4. Algoritmos y relación con el temario

| Módulo | Implementación principal (temario) | Tema | Mejora / referencia (fuera del temario o tema de CNN) |
|---|---|---|---|
| Detección de caras | Viola-Jones: cascadas Haar de OpenCV (frontal + perfil + perfil espejado) **unidas** a un HOG+SVM propio entrenado con caras | 8, 5 | **YuNet** (`FaceDetectorYN`) como referencia y como "modo seguro" |
| Matrículas | Candidatas por bordes verticales (Sobel) + cierre morfológico + relación de aspecto → verificación con HOG+SVM propio | 2, 3, 4, 5 | — |
| Movimiento de cámara | ORB + RANSAC → homografía entre fotogramas, usando solo puntos fuera de las cajas | 6 | Flujo óptico |
| Seguimiento | Predicción con la homografía + **NCC** (`matchTemplate`, `TM_CCOEFF_NORMED`) en una ventana local | 5, 6 | Filtro de Kalman |
| Alineación | Ojos con la cascada Haar de ojos → rotación y escala a una posición canónica | 8, 9 | 5 landmarks de YuNet |
| Reconocimiento | **LBPH** (LBP uniforme por celdas, 59 bins, distancia χ²) como principal; **Eigenfaces** como baseline | 7, 9 | Fisherfaces (PCA + LDA); SFace (embedding CNN) |
| Gesto | Piel en YCrCb o K-means → blob de la mano → HOG + SVM "palma abierta / otra" | 4, 5 | MediaPipe Hands |
| Anonimización | Pixelado = media por bloques | 2 | — |

**Por qué LBPH y no solo Eigenfaces:** el tema 9 dice que la PCA capta la variación de iluminación y que con otra luz la misma persona puede quedar más lejos que otra persona. El LBP del tema 7 es invariante a cambios monótonos de iluminación, así que ataca justo esa limitación. Comparar los dos es un resultado de la presentación.

**Por qué unir detectores (∪):** cada detector clásico falla en casos distintos (frontal, perfil, poca luz). Su unión sube el recall, que es lo que importa (principio 2). Se aplica NMS a la unión.

---

## 5. Detalles por módulo

### 5.1 Caras (`FaceDetector`)
- **Cascadas de OpenCV:** `haarcascade_frontalface_default.xml`, `haarcascade_profileface.xml`, y la de perfil aplicada también a la imagen **espejada**, porque solo detecta un lado. Usar `scaleFactor` 1,1–1,2 y `minNeighbors` bajo (2–3) para priorizar el recall.
- **HOG+SVM propio:**
	- Entrenado en `lab/` con recortes de caras, ventana de 64×64, celdas de 8×8, bloques de 2×2 y 9 bins, con *hard negative mining*.
	- Los pesos se exportan en el formato de `HOGDescriptor.setSVMDetector` (vector w + sesgo).
	- **Verificar en `lab/` que nuestro HOG en NumPy y `cv2.HOGDescriptor` con los mismos parámetros dan descriptores equivalentes.**
- **Fusión:** unir todas las cajas, aplicar NMS con IoU 0,3 y ampliar el margen.
- Detectar cada N = 3 fotogramas. Entre detecciones actúa el tracker.

### 5.2 Matrículas (`PlateDetector`)
- Candidatas:
	1. Sobel en x (las matrículas tienen muchos bordes verticales por los caracteres).
	2. Umbral de Otsu.
	3. Cierre morfológico con un elemento rectangular ancho.
	4. Contornos filtrados por relación de aspecto (≈ 3–6:1) y área.
- Verificación: HOG+SVM propio con ventana de 94×20.
- Detectar cada M = 5 fotogramas.

### 5.3 Tracker (`Tracker`)
- Por cada track se guarda una plantilla en gris (el último recorte detectado).
- En cada fotograma:
	1. Predecir la posición aplicando H_t al centro del track.
	2. Buscar con NCC en una ventana de 2× el tamaño alrededor de la predicción.
	3. Aceptar si NCC ≥ 0,5 y actualizar la plantilla cada pocos fotogramas.
- Asociación de detecciones nuevas a tracks por IoU (greedy).
- **Persistencia fail-closed:** un track sin confirmación sigue tapado durante `max_age` ≈ 0,5 s, con un margen que crece en cada fotograma.

### 5.4 Reconocimiento (`Recognizer`)
- Recorte alineado por los ojos, 100×100, en gris, con ecualización de histograma (tema 2).
- **LBPH:**
	- LBP uniforme (P=8, R=1).
	- Rejilla de 8×8 celdas, un histograma de 59 bins por celda, todos concatenados.
	- Distancia χ² y 1-NN contra la galería.
- **Eigenfaces:** truco de AᵀA, k componentes que expliquen el 90–95 % de la varianza, y k-NN en el espacio reducido.
- **Umbral:** calibrado en `lab/` para FAR ≤ 0,1 % con vídeos propios.
- **Histéresis por track:** pasar a `VISIBLE` solo si se reconoce en ≥ 4 de los últimos 6 intentos; volver a `ANON` en cuanto falle o se pierda el track.
- Se reconoce al crear el track y después cada ~10 fotogramas.

### 5.5 Gesto (`ConsentGesture`)
- **Máscara de piel:** umbrales en YCrCb (Cr 133–173, Cb 77–127, a ajustar) o K-means con k=2–3 sobre (Cr, Cb). Después, apertura morfológica.
- Se buscan blobs de piel que no sean la cara, cerca de ella y a su lado o por encima.
- **Clasificador:** HOG del blob reescalado a 64×64 + SVM "palma abierta / otra", entrenado con fotos propias.
- **Consentimiento:** palma ≥ 3 s **y** cara detectada por la cascada frontal (mira a la cámara). Entonces:
	- se calcula su histograma LBPH y se añade a la **galería de sesión** (solo en memoria);
	- el track pasa a `VISIBLE`;
	- se muestra en pantalla "consentimiento registrado".

### 5.6 Modo CNN (opcional, tema de CNNs)
- `FaceDetectorYN` de OpenCV con YuNet (ONNX), detrás de la misma interfaz `FaceDetector`.
- Uso:
	- en `lab/`, como **referencia** para medir cuántas caras pierde el pipeline clásico;
	- en la app, como interruptor "modo seguro".

---

## 6. Estructura del repo

```
lab/
  anon/            # implementaciones propias en NumPy: hog.py, lbp.py, eigenfaces.py, ncc.py,
                   # orb_homography.py, skin.py, nms.py, pixelate.py
  train/           # train_face_svm.py, train_plate_svm.py, train_palm_svm.py, build_eigenfaces.py
  eval/            # leak_rate.py, detection_pr.py, recog_far_frr.py, benchmark.py
  export/          # export_models.py → models/ (formato que lee Android)
  notebooks/       # exploración y figuras para la presentación
  tests/
android/
  app/src/main/java/.../  camera/ detect/ track/ recognize/ consent/ anonymize/ Pipeline.java Config.java
  app/src/main/assets/    # modelos exportados + cascadas XML
models/  data/            # en .gitignore
```

---

## 7. Evaluación (para la presentación)

- **Tasa de fugas:** porcentaje de fotogramas con alguna cara o matrícula sin tapar, en vídeos propios anotados. Comparar:
	- Viola-Jones solo;
	- + HOG;
	- + tracker NCC;
	- + homografía;
	- vs YuNet.
- **Detección:** precisión y recall de cada detector en vídeos propios y en una muestra de WIDER FACE (frontales vs de perfil vs pequeñas).
- **Reconocimiento:** FAR/FRR y ROC de Eigenfaces vs LBPH (vs SFace como referencia), con iluminación variable.
- **Rendimiento:** fps en el móvil por módulo.
- **Ética:** RGPD (los datos biométricos son categoría especial) y por qué el diseño es fail-closed.

---

## 8. Hitos

1. App Android con CameraX + OpenCV mostrando la cámara + Viola-Jones + pixelado.
2. `lab/`: HOG propio + SVM de caras → exportar → `setSVMDetector` en Android → fusión con NMS.
3. Tracker con NCC + persistencia fail-closed.
4. ORB + RANSAC (homografía) integrada en el tracker.
5. Matrículas (candidatas morfológicas + HOG+SVM).
6. Lista blanca: alineación por los ojos + LBPH (y Eigenfaces) + calibración + histéresis.
7. Gesto de consentimiento + galería de sesión.
8. Evaluación completa en `lab/` + modo CNN (YuNet) como referencia.

---

## 9. Reglas para Claude Code

- **En `lab/`:** los algoritmos del temario (HOG, LBP, Eigenfaces, NCC, NMS, pixelado, segmentación de piel) se implementan **nosotros en NumPy**. OpenCV y scikit-image solo para verificar que el resultado coincide o para lo que no es objeto del proyecto (lectura de vídeo, ORB, RANSAC).
- **En `android/`:** se puede usar OpenCV nativo si carga **nuestros** modelos o si es la operación estándar equivalente (`matchTemplate`, `HOGDescriptor`, `findHomography`). Cualquier sustitución así se documenta en el código, indicando a qué función de `lab/` equivale.
- Todos los parámetros van en `lab/anon/config.py` y `Config.java`, con los mismos nombres. Nada de números mágicos.
- Cada módulo de `lab/` lleva tests (`pytest`). Antes de dar una tarea por acabada, ejecutar los tests y, si se ha tocado el pipeline, `python lab/eval/leak_rate.py` sobre el vídeo de muestra.
- **Nunca relajar un principio de la sección 1** para ganar fps o comodidad. Si hay conflicto, preguntar.
- No descargar datasets ni modelos sin indicarlo. Nunca subir a git `models/`, `data/` ni nada con caras reales.