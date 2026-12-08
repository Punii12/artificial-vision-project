package dev.outis

/**
 * Parámetros de la app. Nada de números mágicos fuera de aquí.
 *
 * Si un parámetro también existe en lab/anon/config.py, se llama igual y vale lo mismo
 * (lo comprueba lab/tests/test_entorno.py).
 */
object Config {

    // --- Cámara ---

    /** Resolución pedida a CameraX, en la orientación del sensor (apaisada). En vertical llega como 480×640. */
    const val CAPTURE_WIDTH = 640
    const val CAPTURE_HEIGHT = 480

    /**
     * Grados de más, por encima de 45°, que hay que inclinar el móvil para que cuente como girado
     * (DeviceRotation). Evita que el fotograma salte de vertical a horizontal con el móvil inclinado justo en medio.
     */
    const val ROTATION_HYSTERESIS_DEG = 15

    // --- Detección de caras (YuNet) ---

    const val YUNET_ASSET = "yunet.onnx"

    /**
     * Lado largo de la imagen que ve el detector. Las cajas se reescalan al fotograma completo.
     * 640 = el fotograma entero sin reducir. En el POCO X5 Pro (2026-11-26): 640 → 24 fps,
     * 480 → 30 fps, 320 → pierde muchas caras lejanas. Se elige 640 porque el recall manda (principio 2).
     */
    const val DETECT_LONG_SIDE = 640

    /** Valores que ofrece el control de depuración para DETECT_LONG_SIDE. */
    val DETECT_LONG_SIDE_OPTIONS = intArrayOf(240, 320, 480, 640)

    /** Bajo a propósito: el recall manda (principio 2). Los ejemplos de OpenCV usan 0,9. */
    const val YUNET_SCORE_THRESHOLD = 0.5f
    const val YUNET_NMS_THRESHOLD = 0.3f
    const val YUNET_TOP_K = 5000

    // --- Tracker v3: movimiento de la cámara con ORB + RANSAC (CLAUDE.md §5.2, ARCHITECTURE §3.5c) ---
    // Mismos nombres y valores que en lab/anon/config.py (lo comprueba un test).

    /**
     * Apagado por defecto hasta probarlo en el móvil: cuesta unos milisegundos por fotograma, y con la
     * NCC se vio que una predicción mala molesta más de lo que ayuda. Se enciende desde "Depuración".
     */
    const val TRACK_USE_CAMERA_MOTION = false

    /** Lado largo de la imagen en gris donde se buscan los puntos ORB. */
    const val MOTION_LONG_SIDE = 320

    /** Puntos ORB por fotograma. */
    const val ORB_FEATURES = 500

    /** Ratio test de Lowe: un emparejamiento vale si está claramente más cerca del mejor candidato que del segundo. */
    const val MATCH_RATIO = 0.75f

    /** Error máximo (px, en la imagen de MOTION_LONG_SIDE) de un inlier en findHomography con RANSAC. */
    const val RANSAC_REPROJ_PX = 3.0

    /** Con menos inliers, se supone que la cámara no se ha movido (identidad). */
    const val MOTION_MIN_INLIERS = 15

    /** Las cajas de las caras se amplían esto antes de excluirlas: las personas se mueven por su cuenta. */
    const val MOTION_MASK_MARGIN = 0.5f

    /** |det(parte lineal) − 1| máximo entre dos fotogramas seguidos: más sería un zoom imposible. */
    const val MOTION_MAX_SCALE_CHANGE = 0.3

    /** |h31|, |h32| máximos (en la imagen de MOTION_LONG_SIDE): más perspectiva sería un error de RANSAC. */
    const val MOTION_MAX_PERSPECTIVE = 0.002

    // --- Matrículas: CNN propia, CenterNet sobre MobileNetV3-small (CLAUDE.md §5.3, ARCHITECTURE §3.7) ---
    // Entrenada en lab/ con UC3M-LP. Los que también están en lab/anon/config.py se llaman igual (test).

    /** Exportado por lab/export/export_plate_cnn.py y copiado a assets/models/ (fuera de git). */
    const val PLATE_CNN_ASSET = "models/plate_cnn.onnx"

    /** Paso de la rejilla de salida de la red (px). */
    const val PLATE_CNN_STRIDE = 8

    /** Pico mínimo del heatmap para aceptar una matrícula (calibrado con la CNN sola en lab/eval/plate_cnn_eval.py). */
    const val PLATE_CNN_THRESHOLD = 0.3f

    /** Como mucho, estas matrículas por imagen (las de más puntuación). */
    const val PLATE_CNN_MAX_DETECTIONS = 20

    /** Margen de la máscara de una matrícula, como ANON_MARGIN para las caras. */
    const val PLATE_ANON_MARGIN = 0.15f

    // --- Matrículas dentro de vehículos (rama matriculas-coches; lab/anon/plate_search.py::combine_single) ---
    // La CNN de matrículas tiene también una cabeza de vehículos: una sola pasada sobre el fotograma da los dos.
    // Se busca en un hilo aparte (PlateWorker), sin frenar el fotograma.

    /** Paso de la rejilla de la cabeza de vehículos (px): los vehículos son grandes, basta con 16. */
    const val VEHICLE_CNN_STRIDE = 16

    /**
     * Vehículos de esa cabeza que cuentan. Con 0,3, el 92 % de las matrículas de UC3M-LP test caen dentro de
     * uno, como con NanoDet (93 %), que hacía falta aparte y tardaba 3 veces más (lab/eval/plate_cars_eval.py).
     */
    const val VEHICLE_HEAD_THRESHOLD = 0.3f

    /** Como mucho, estos vehículos por fotograma (los de más puntuación). */
    const val VEHICLE_MAX_DETECTIONS = 20

    /** Las cajas de esa cabeza se quedan algo cortas: "dentro del vehículo" se mira con la caja ampliada esto. */
    const val VEHICLE_GATE_MARGIN = 0.2f

    /**
     * Los vehículos más estrechos que esto (px del fotograma de 640) se recortan y se amplían para buscar sus
     * matrículas, que serán pequeñas: las de < 40 px pasan de 80 % a 90 % tapadas, por ~18 ms más en el PC.
     */
    const val VEHICLE_CROP_MAX_WIDTH = 300

    /** El recorte, con este margen por lado (la caja se queda corta)… */
    const val VEHICLE_CROP_MARGIN = 0.2f

    /** …ampliado ×1,5… */
    const val PLATE_CROP_UPSCALE = 1.5f

    /** …sin pasar de este lado largo… */
    const val PLATE_CROP_MAX_SIDE = 384

    /** …y saltándose los recortes más pequeños que esto: su matrícula no se puede leer. */
    const val PLATE_CROP_MIN_SIDE = 16

    /** Como mucho, los recortes de los 6 vehículos más seguros: un tope para escenas llenas. */
    const val PLATE_MAX_CROPS = 6

    /** Umbral de una matrícula hallada en esos recortes: ampliada, puntúa más (0,45 deja menos FP que 0,4). */
    const val VEHICLE_CROP_THRESHOLD = 0.45f

    /**
     * Fuera de los vehículos, una matrícula solo cuenta con esta puntuación o más: son los coches tan cercanos que
     * no se ven enteros. El texto y los teclados se quedaban por debajo de 0,45.
     */
    const val PLATE_FULL_THRESHOLD = 0.5f

    /** Si una matrícula sale dos veces (dos picos muy juntos), se queda una. */
    const val PLATE_MERGE_NMS_IOU = 0.3f

    /** Una matrícula "está en" un vehículo si el 90 % de ella cae dentro de su caja. */
    const val PLATE_IN_CAR_FRACTION = 0.9f

    /**
     * Umbral de una matrícula dentro de un vehículo (lab/eval/plate_cars_eval.py). 0,3 → 0,4: los falsos positivos
     * en coches con texto bajaban a la mitad, perdiendo solo matrículas < 40 px, que no se pueden leer.
     */
    const val PLATE_IN_CAR_THRESHOLD = 0.4f

    /**
     * Fotogramas de descanso entre el final de una búsqueda de matrículas y el principio de la siguiente. En el
     * POCO, con NanoDet, una búsqueda tardaba 450–500 ms y, buscando sin parar, ocupaba la CPU que necesitan las
     * caras (10–12 fps).
     * Las matrículas importan menos que las caras; entre búsquedas, el flujo óptico mueve las máscaras.
     */
    const val PLATE_SEARCH_REST = 5

    // --- Seguimiento de matrículas con flujo óptico (Lucas-Kanade; track/PlateTracker.kt, track/LkFlow.kt) ---
    // En cada fotograma, la caja de cada matrícula se mueve con sus puntos: sigue al coche y al móvil.

    /** Puntos (esquinas) por track, como mucho. */
    const val FLOW_MAX_POINTS = 20

    /** Si le quedan menos, se buscan esquinas nuevas dentro de su caja. */
    const val FLOW_RESEED_BELOW = 8

    /** Con menos puntos válidos que estos, el flujo de ese fotograma no vale (el track se da por perdido). */
    const val FLOW_MIN_POINTS = 3

    /** Ventana de Lucas-Kanade (px) y niveles de la pirámide: desplazamientos de hasta ~80 px entre fotogramas. */
    const val FLOW_WINDOW = 21
    const val FLOW_LEVELS = 3

    /** Un punto vale si al seguirlo hacia delante y luego hacia atrás vuelve a menos de esto (px). */
    const val FLOW_FB_MAX_PX = 1.5f

    /** Cambio de tamaño máximo de una caja entre dos fotogramas seguidos (y su inverso). */
    const val FLOW_MAX_SCALE_STEP = 1.15f

    /** Fotogramas seguidos sin flujo que aguanta un track antes de borrarse (~0,5 s)… */
    const val FLOW_MAX_LOST = 15

    /** …y mientras tanto su máscara crece esto por fotograma (sin flujo, no sabemos hacia dónde se ha movido). */
    const val FLOW_LOST_GROWTH = 0.1f

    /** Tope de ese crecimiento (por lado, relativo a la caja). */
    const val FLOW_LOST_MAX_GROWTH = 0.6f

    /** Si una detección no se puede traer con el flujo hasta el fotograma actual, se tapa con este margen extra. */
    const val FLOW_FORWARD_FAIL_MARGIN = 0.3f

    /** IoU mínimo para asociar una detección (ya traída al fotograma actual) con su track. */
    const val PLATE_TRACK_IOU_MIN = 0.2f

    /** Búsquedas seguidas que aguanta un track sin que se vuelva a encontrar su matrícula (fail-closed). */
    const val PLATE_MAX_MISSED_DETECTIONS = 2

    // --- Modo clásico (demo): Viola-Jones (CLAUDE.md §5.1) ---

    const val HAAR_FRONTAL_ASSET = "cascades/haarcascade_frontalface_default.xml"
    const val HAAR_PROFILE_ASSET = "cascades/haarcascade_profileface.xml"

    /** Cada escala de la pirámide es 1,1 veces más pequeña que la anterior (CLAUDE.md: 1,1–1,2). */
    const val HAAR_SCALE_FACTOR = 1.1

    /** Detecciones solapadas que hacen falta para aceptar una cara (CLAUDE.md: 2–3). */
    const val HAAR_MIN_NEIGHBORS = 3

    /** NMS sobre la unión de frontal, perfil y perfil espejado. */
    const val CLASSIC_NMS_IOU = 0.3f

    /**
     * Lado largo de la imagen de detección al pasar al modo clásico: las tres cascadas a 640 px serían
     * demasiado lentas. Se puede cambiar luego con el botón de "Depuración", como en YuNet.
     */
    const val CLASSIC_DETECT_LONG_SIDE = 320

    // --- Tracker v1 (ARCHITECTURE §2 y §3.5) ---

    /** IoU mínimo para asociar una detección a un track. Por debajo, la detección abre un track nuevo. */
    const val TRACK_IOU_MIN = 0.3f

    /**
     * Fotogramas seguidos que un track puede pasar sin detección y seguir tapado. Al siguiente se borra.
     * Se cuentan fotogramas procesados, no tiempo: 5 ≈ 0,2 s a 24 fps (si baja el ritmo, el track dura
     * más tiempo, que es el lado seguro). Basta para que YuNet vuelva a encontrar la cara.
     * Antes eran 15 con un margen que crecía en cada fotograma: de cerca acababa tapando casi toda la pantalla.
     */
    const val TRACK_MAX_AGE = 5

    /**
     * Mientras un track está perdido, su caja sigue moviéndose a la velocidad estimada de la cara,
     * sin cambiar de tamaño. Esa velocidad (px por fotograma) es una media exponencial de lo que se ha
     * desplazado la caja entre detecciones; este es el peso de la medida nueva. Con 1 se usaría solo la
     * última medida, que sigue antes a la cara pero tiembla con el ruido de YuNet; con valores más bajos,
     * la velocidad es más suave pero tarda más en ajustarse.
     */
    const val TRACK_VELOCITY_SMOOTHING = 0.5f

    // --- Caras: YuNet cada pocos fotogramas + flujo óptico (rama caras-flujo; ARCHITECTURE §3.5d) ---

    /**
     * Encendido por defecto (decidido con el usuario el 2026-12-03): YuNet a 640 px costaba ~60 ms por
     * fotograma en el POCO, el 85 % del tiempo, y la app iba a ~14 fps. Entre detecciones, cada cara se mueve
     * con el flujo óptico (FaceFlow). Se puede apagar desde "Depuración" (YuNet en cada fotograma).
     */
    const val FACE_USE_FLOW = true

    /**
     * YuNet se ejecuta en 1 de cada 3 fotogramas (decidido con el usuario el 2026-12-03). Una cara que entra en
     * plano puede tardar hasta 2 fotogramas en taparse. Si el flujo de alguna cara falla, YuNet se ejecuta en el
     * siguiente fotograma sin esperar (fail-closed).
     */
    const val FACE_DETECT_EVERY = 3

    /**
     * Fotogramas sin YuNet que aguanta una cara que el flujo sigue encontrando: 2 × FACE_DETECT_EVERY, así que
     * tolera una detección fallida y se borra en la segunda. Mucho menos que con la NCC (24): las máscaras que
     * se van detrás de otra cosa ("fantasma") molestaban.
     */
    const val FACE_FLOW_MAX_MISSES = 6

    // --- Tracker v2: relocalización por NCC (CLAUDE.md §5.2, ARCHITECTURE §3.5b) ---

    /**
     * Tracker v2 (NCC) apagado por defecto (decidido con el usuario el 2026-12-02): al probarlo, cuando la cara
     * desaparecía, la máscara se iba detrás de otros objetos. La NCC siempre encuentra un máximo, y no sabe
     * qué es una cara. Se puede encender desde "Depuración" para compararlo con el v1.
     */
    const val TRACK_USE_NCC = false

    /**
     * Fotogramas que la NCC puede mantener vivo un track sin que YuNet lo detecte: 24 ≈ 1 s a 24 fps
     * (decidido con el usuario el 2026-12-02). Cubre giros de cabeza o perfiles breves. Si la NCC deja de
     * encontrarlo, se borra a los TRACK_MAX_AGE fotogramas, como en el v1.
     */
    const val TRACK_NCC_MAX_AGE = 24

    /** Lado largo de la imagen en gris donde se busca por NCC. Reducida: las plantillas salen pequeñas y la búsqueda, barata. */
    const val NCC_LONG_SIDE = 320

    /** La búsqueda se hace en una ventana de este número de veces el tamaño de la plantilla, centrada en la predicción. */
    const val NCC_SEARCH_SCALE = 2f

    /** NCC mínima para aceptar que se ha encontrado la cara (CLAUDE.md §5.2). */
    const val NCC_MIN_SCORE = 0.5f

    /**
     * Cada cuántos fotogramas se renueva la plantilla mientras YuNet sigue detectando la cara. Solo se toma
     * de detecciones de YuNet, nunca de lo que encuentra la NCC, para que no se vaya desviando hacia el fondo.
     */
    const val NCC_TEMPLATE_EVERY = 5

    /** Lado mínimo de una plantilla (en la imagen de NCC). Con menos píxeles, la NCC encaja en cualquier sitio. */
    const val NCC_MIN_TEMPLATE_PX = 12

    /**
     * Desviación típica mínima (niveles de gris) de una plantilla. Una plantilla lisa no se guarda: con ella,
     * OpenCV devuelve NCC = 1 en todas partes (lab/anon/ncc.py, test_ncc.py).
     */
    const val NCC_MIN_TEMPLATE_STD = 5.0

    // --- Consentimiento: gesto (H6) y lista blanca (H7) (rama consentimiento; CLAUDE.md §5.4, ARCHITECTURE §3.8) ---
    // Una cara solo se destapa con una confirmación positiva: la palma abierta junto a ella durante 3 s, o ser
    // reconocida como alguien dado de alta en la lista blanca. Ante cualquier duda, vuelve a taparse.

    /** Encendido por defecto si están los modelos; se apaga desde "Depuración" (entonces se tapa todo). */
    const val CONSENT_ENABLED = true

    /** SFace de opencv_zoo (Apache 2.0, fuera de git): la firma de una cara, 128 números. */
    const val SFACE_ASSET = "models/sface.onnx"

    /** Gesture Recognizer de MediaPipe (Apache 2.0, fuera de git): manos y gestos (palma abierta). */
    const val GESTURE_ASSET = "models/gesture_recognizer.task"

    /**
     * Similitud (coseno) mínima con alguien de la lista blanca. Calibrada con LFW (lab/eval/sface_calibration.py),
     * con la cara de 32 a 80 px: con 0,45, el 0,002 % de las parejas de personas distintas pasa (1 de cada 50 000)
     * y el 92–96 % de las de la misma persona. El 0,363 de opencv_zoo deja pasar el 0,1 % (1 de cada 1000), y el
     * 0,5 que había perdía el 9–15 % de las buenas. El error grave es destapar a un desconocido (principio 7).
     */
    const val SFACE_COSINE_THRESHOLD = 0.45f

    /** Histéresis (CLAUDE.md §5.4): VISIBLE con ≥ 4 de los últimos 6 reconocimientos de la misma persona… */
    const val WHITELIST_HISTORY = 6
    const val WHITELIST_NEEDED = 4

    /** Caras que se reconocen como mucho en cada fotograma clave (SFace cuesta por cara). */
    const val RECOGNIZE_PER_KEYFRAME = 2

    /** Gesto: la palma abierta, junto a la cara (a su lado o por encima), durante 3 s seguidos… */
    const val PALM_HOLD_MS = 3000L

    /**
     * …sin dejar de contar más de esto. Las manos se buscan cada 3 fotogramas o más (150–300 ms, según lo ocupado
     * que esté el hilo con SFace), y MediaPipe a veces falla una búsqueda. Con 600 ms bastaban dos fallos seguidos
     * para empezar de cero, y en el POCO la cuenta "se paraba y volvía a empezar" (2026-12-03).
     */
    const val PALM_GAP_MS = 1000L

    /** "Junto a la cara": hasta 1,5 anchos a cada lado, 1,5 altos por encima y medio alto por debajo. */
    const val PALM_ZONE_SIDE = 1.5f
    const val PALM_ZONE_ABOVE = 1.5f
    const val PALM_ZONE_BELOW = 0.5f

    /**
     * …pero no sobre la cara: una palma cuyo centro cae en la caja de una cara, ampliada un 25 % por lado, no
     * cuenta para nadie. Taparse la cara con la mano es el gesto de "no me grabes". Con la mano tapando media
     * cara, su centro queda a ≤ 0,75 anchos del centro de la cara; levantada a un lado, a ~1–1,5.
     */
    const val PALM_FACE_EXCLUSION = 0.25f

    /** Puntuación mínima del gesto "Open_Palm" de MediaPipe. */
    const val PALM_MIN_SCORE = 0.6f

    /**
     * Las manos se buscan como mucho 1 de cada 3 fotogramas, sobre el fotograma con este lado largo. Antes se
     * reducía a 320, pero no ahorraba casi nada: MediaPipe busca las palmas en una copia de 192×192 de toda la
     * imagen, y luego recorta cada mano de la imagen que recibe para sacar sus 21 puntos. A 320, una mano de
     * 70 px salía borrosa al ampliarla a 224: peores puntos y, probablemente, peor gesto (en el POCO, a veces
     * costaba que el gesto contara; 2026-12-03).
     */
    const val GESTURE_EVERY = 3
    const val GESTURE_LONG_SIDE = 640

    /**
     * Galería del gesto (solo en memoria, CLAUDE.md §5.4): de quien da el consentimiento con la palma se guardan
     * 5 firmas, de frente, con al menos 300 ms entre ellas, para reconocerlo si vuelve. Como mucho 20 personas
     * (al llegar, se olvida la más antigua).
     */
    const val GALLERY_SAMPLES = 5
    const val GALLERY_SPACING_MS = 300L
    const val GALLERY_MAX_PEOPLE = 20

    /** "De frente", según los puntos de YuNet: ojos casi horizontales y la nariz casi entre ellos. */
    const val FRONTAL_MAX_ROLL_DEG = 20f
    const val FRONTAL_MAX_NOSE_OFFSET = 0.25f

    /** Alta en la lista blanca: 5 firmas de la cara, de frente, con al menos 300 ms entre ellas… */
    const val ENROLL_SAMPLES = 5
    const val ENROLL_SPACING_MS = 300L

    /** …de una cara de al menos 80 px de ancho, y parecidas entre sí (si no, pueden ser dos personas)… */
    const val ENROLL_MIN_FACE_PX = 80f
    const val ENROLL_MIN_SELF_SIMILARITY = 0.5f

    /** …en 20 s como mucho. */
    const val ENROLL_TIMEOUT_MS = 20_000L

    // --- Anonimización ---

    /**
     * Cada lado de la caja crece esta fracción de su tamaño antes de pixelar (0,15 → 1,3× de ancho y de alto).
     * Con 0,25 (1,5×), una cara cercana dejaba tapado casi todo el ancho de la pantalla.
     */
    const val ANON_MARGIN = 0.15f

    /** Bloques en el lado largo de la zona pixelada. Pocos, para que sea irreversible (principio 5). */
    const val PIXELATE_BLOCKS = 8

    /**
     * Lado mínimo de un bloque, en píxeles del fotograma (640×480). En una cara lejana, 8 bloques por lado
     * salían de 3–4 px: casi tantos bloques como píxeles tenía la cara, y el pixelado apenas se distinguía
     * de la cara sin tapar. Si los bloques quedarían por debajo de este tamaño, se usan bloques de este
     * tamaño y, por tanto, menos bloques: más grueso, nunca más fino.
     */
    const val PIXELATE_MIN_BLOCK_PX = 8f

    // --- Grabación (ARCHITECTURE §3.6) ---

    /** Carpeta dentro de Movies/ donde se guardan los vídeos. */
    const val RECORD_FOLDER = "Outis"

    /**
     * Fotogramas por segundo que se le anuncian al codificador. Es orientativo: cada fotograma lleva la marca
     * de tiempo del momento en que se pinta, así que el vídeo sale al ritmo real del pipeline (~24 fps).
     */
    const val RECORD_FRAME_RATE = 30

    /** Bits por segundo del H.264. A 480×640 y ~24 fps, 4 Mbit/s da buena calidad (~30 MB por minuto). */
    const val RECORD_BIT_RATE = 4_000_000
}
