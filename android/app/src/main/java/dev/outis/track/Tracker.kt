package dev.outis.track

import dev.outis.Config
import dev.outis.geom.Box
import dev.outis.geom.Homography

/** Un track de cara, en coordenadas del fotograma completo. */
class Track internal constructor(val id: Int, detection: Box) {

    /** Última caja medida: detectada por YuNet o, en el tracker v2, encontrada por NCC. */
    var lastMeasured: Box = detection
        private set

    /** Velocidad estimada de la caja, en píxeles por fotograma. Un track nuevo empieza quieto. */
    var vx = 0f
        private set
    var vy = 0f
        private set

    /** Fotogramas desde que se creó el track. */
    var age = 0
        internal set

    /** Fotogramas desde la última detección de YuNet (0 = detectado en este fotograma). */
    var misses = 0
        internal set

    /** Fotogramas desde la última medida, de YuNet o de NCC (0 = medido en este fotograma). */
    var sinceMeasured = 0
        internal set

    /** No lo ha detectado YuNet en este fotograma (se tapa con su caja actual). */
    val isLost: Boolean get() = misses > 0

    /** Perdido para YuNet, pero encontrado por NCC en este fotograma. */
    val isRelocalized: Boolean get() = misses > 0 && sinceMeasured == 0

    /**
     * Dónde está la cara ahora: la caja medida en este fotograma o, si no se ha medido, la última medida
     * desplazada a velocidad constante. Nunca cambia de tamaño mientras no se mide.
     */
    val box: Box get() = if (sinceMeasured == 0) lastMeasured else predict(sinceMeasured)

    /** La última caja medida, desplazada `frames` fotogramas a velocidad constante. */
    internal fun predict(frames: Int): Box =
        lastMeasured.copy(x = lastMeasured.x + vx * frames, y = lastMeasured.y + vy * frames)

    /** YuNet lo ha detectado en este fotograma. */
    internal fun detected(detection: Box, smoothing: Float) {
        measured(detection, smoothing)
        misses = 0
    }

    /** NCC lo ha encontrado en este fotograma (YuNet no): se mueve, pero `misses` sigue contando. */
    internal fun relocalized(found: Box, smoothing: Float) = measured(found, smoothing)

    /**
     * Tracker v3: la cámara se ha movido `motion` desde el fotograma anterior. La última medida se lleva a las
     * coordenadas del fotograma actual, así que la velocidad (que se mide desde ella) es solo la de la cara.
     */
    internal fun compensate(motion: Homography) {
        lastMeasured = motion.moveBox(lastMeasured)
    }

    /** Actualiza la velocidad y la caja con una medida nueva. */
    private fun measured(box: Box, smoothing: Float) {
        // Desplazamiento medio por fotograma desde la última medida. Si lleva k fotogramas sin medirse,
        // el desplazamiento abarca k + 1 fotogramas.
        val frames = sinceMeasured + 1
        val mx = (box.centerX - lastMeasured.centerX) / frames
        val my = (box.centerY - lastMeasured.centerY) / frames
        vx += smoothing * (mx - vx)
        vy += smoothing * (my - vy)
        lastMeasured = box
        sinceMeasured = 0
    }
}

private val Box.centerX: Float get() = x + w / 2
private val Box.centerY: Float get() = y + h / 2

/**
 * Busca un track perdido en el fotograma actual (tracker v2: NCC). Kotlin puro: la implementación con
 * OpenCV es NccRelocalizer; en los tests, una falsa.
 */
fun interface Relocalizer {
    /** Dónde está ahora el track `trackId`, buscando cerca de `predicted` (coordenadas del fotograma), o null. */
    fun find(trackId: Int, predicted: Box): Box?

    /**
     * Antes de los `find` de un fotograma, los tracks por los que se va a preguntar: así se pueden buscar todos
     * de una vez (FaceFlow: una sola llamada al flujo óptico para todas las caras).
     */
    fun prepare(trackIds: List<Int>) {}
}

/**
 * Tracker: asociación greedy por IoU + persistencia fail-closed con velocidad constante (v1); si se le pasa
 * un `Relocalizer`, relocalización de los tracks perdidos, por NCC (v2) o por flujo óptico (FaceFlow, con YuNet
 * cada pocos fotogramas); y si se le pasa el movimiento de la cámara (una homografía), compensación de ese
 * movimiento antes de predecir (v3).
 * CLAUDE.md §5.2, ARCHITECTURE §2, §3.5 y §3.5b.
 *
 * Un track se borra cuando lleva más de `maxAge` fotogramas sin medirse (ni YuNet ni el relocalizador lo
 * encuentran), o más de `nccMaxAge` (o el `relocalizerMaxAge` de `update`) sin que YuNet lo detecte, aunque el
 * relocalizador lo siga encontrando: alarga la vida de una máscara, pero no indefinidamente (podría haberse
 * enganchado al fondo). Sin `Relocalizer`, es el v1.
 *
 * Kotlin puro, sin OpenCV ni Android: se testea con JUnit en el PC. Uso desde un solo hilo.
 * Aún no hay estados ANON/VISIBLE: hasta que existan el gesto o la lista blanca, todos los tracks se tapan.
 */
class Tracker(
    private val iouMin: Float = Config.TRACK_IOU_MIN,
    private val maxAge: Int = Config.TRACK_MAX_AGE,
    private val nccMaxAge: Int = Config.TRACK_NCC_MAX_AGE,
    private val anonMargin: Float = Config.ANON_MARGIN,
    private val velocitySmoothing: Float = Config.TRACK_VELOCITY_SMOOTHING,
) {
    private val live = ArrayList<Track>()
    private var nextId = 1

    /** Tracks vivos tras el último `update`: los detectados en ese fotograma y los perdidos que aún no se han borrado. */
    val tracks: List<Track> get() = live

    /** Las detecciones del último `update` y, para cada una, el id del track al que ha ido (o que ha abierto). */
    private var lastDetections: List<Box> = emptyList()
    private var lastDetectionIds = IntArray(0)

    /** Id del track de cada detección del último `update`, en su orden. */
    val detectionTrackIds: IntArray get() = lastDetectionIds

    /**
     * Avanza un fotograma. `detections`: las cajas detectadas en él, en coordenadas del fotograma.
     * `cameraMotion`: cómo se ha movido la cámara desde el fotograma anterior (v3, ORB + RANSAC).
     * `relocalizer`: con él, los tracks que YuNet no encuentra se buscan por NCC (v2) o con flujo óptico
     * (FaceFlow). Va el último para poder pasarlo como lambda.
     * `relocalizerMaxAge`: fotogramas sin YuNet que aguanta un track que el relocalizador sigue encontrando.
     * Sin ninguno de los dos, es el v1.
     *
     * Devuelve lo que hay que tapar en este fotograma, con el margen ya aplicado:
     * todas las detecciones ∪ todos los tracks perdidos que siguen vivos.
     */
    fun update(
        detections: List<Box>,
        cameraMotion: Homography? = null,
        relocalizerMaxAge: Int = nccMaxAge,
        relocalizer: Relocalizer? = null,
    ): List<Box> {
        // v3: primero, lo que se ha movido la cámara. Después, lo que se mueve cada cara (su velocidad).
        if (cameraMotion != null) for (track in live) track.compensate(cameraMotion)

        // Se asocia contra donde debería estar cada track en este fotograma si sigue a la misma velocidad,
        // no contra su última caja: así una cara rápida o que vuelve tras unos fotogramas perdida
        // conserva su track.
        val predicted = live.map { it.predict(it.sinceMeasured + 1) }
        val match = greedyIouMatch(predicted, detections, iouMin)
        val taken = BooleanArray(detections.size)
        val ids = IntArray(detections.size)
        relocalizer?.prepare(live.indices.filter { match[it] < 0 }.map { live[it].id })
        for ((i, track) in live.withIndex()) {
            track.age++
            val d = match[i]
            if (d >= 0) {
                track.detected(detections[d], velocitySmoothing)
                taken[d] = true
                ids[d] = track.id
                continue
            }
            track.misses++
            // v2: se busca por NCC cerca de donde debería estar. Si lo que encuentra es una cara que YuNet sí
            // ha detectado en este fotograma, es otra persona (ya tapada y con su track): no vale.
            val found = relocalizer?.find(track.id, predicted[i])
                ?.takeIf { box -> detections.none { it.iou(box) >= iouMin } }
            if (found != null) track.relocalized(found, velocitySmoothing) else track.sinceMeasured++
        }
        live.removeAll { it.sinceMeasured > maxAge || it.misses > relocalizerMaxAge }
        for ((d, box) in detections.withIndex()) {
            if (taken[d]) continue
            val track = Track(nextId++, box)
            live += track
            ids[d] = track.id
        }
        lastDetections = detections
        lastDetectionIds = ids
        return cover(emptySet())
    }

    /**
     * Qué se tapa en el fotograma del último `update` (ARCHITECTURE §2), con el margen ya aplicado. Las
     * detecciones entran tal cual, estén asociadas o no, así que una cara nueva se tapa en el mismo fotograma en
     * que aparece. Los tracks detectados en ese fotograma ya están cubiertos por su detección; faltan los
     * perdidos: donde los ha encontrado el relocalizador o, si no, en su posición predicha.
     *
     * `visible`: tracks con consentimiento (FaceConsent): ni su detección ni su caja se tapan. Todo lo demás, sí.
     */
    fun cover(visible: Set<Int>): List<Box> {
        val cover = ArrayList<Box>(lastDetections.size + live.size)
        for ((d, box) in lastDetections.withIndex()) if (lastDetectionIds[d] !in visible) cover += box.expanded(anonMargin)
        for (track in live) if (track.isLost && track.id !in visible) cover += coverBox(track)
        return cover
    }

    /** Lo que se tapa de un track: su caja actual (la de NCC o la predicha, si está perdido) con ANON_MARGIN. */
    fun coverBox(track: Track): Box = track.box.expanded(anonMargin)
}
