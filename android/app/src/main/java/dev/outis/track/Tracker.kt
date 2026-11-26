package dev.outis.track

import dev.outis.Config
import dev.outis.geom.Box

/** Un track de cara, en coordenadas del fotograma completo. */
class Track internal constructor(val id: Int, detection: Box) {

    /** Última caja detectada. */
    var lastDetection: Box = detection
        private set

    /** Velocidad estimada de la caja, en píxeles por fotograma. Un track nuevo empieza quieto. */
    var vx = 0f
        private set
    var vy = 0f
        private set

    /** Fotogramas desde que se creó el track. */
    var age = 0
        internal set

    /** Fallos seguidos: fotogramas desde la última detección (0 = detectado en este fotograma). */
    var misses = 0
        internal set

    val isLost: Boolean get() = misses > 0

    /**
     * Dónde está la cara ahora: la caja detectada en este fotograma o, si está perdido, la última detectada
     * desplazada a velocidad constante. Nunca cambia de tamaño.
     */
    val box: Box get() = if (misses == 0) lastDetection else predict(misses)

    /** La última caja detectada, desplazada `frames` fotogramas a velocidad constante. */
    internal fun predict(frames: Int): Box =
        lastDetection.copy(x = lastDetection.x + vx * frames, y = lastDetection.y + vy * frames)

    /** Se ha detectado en este fotograma: actualiza la velocidad y la caja. */
    internal fun observe(detection: Box, smoothing: Float) {
        // Desplazamiento medio por fotograma desde la última detección. Si ha estado perdido k fotogramas,
        // el desplazamiento abarca k + 1 fotogramas.
        val frames = misses + 1
        val mx = (detection.centerX - lastDetection.centerX) / frames
        val my = (detection.centerY - lastDetection.centerY) / frames
        vx += smoothing * (mx - vx)
        vy += smoothing * (my - vy)
        lastDetection = detection
        misses = 0
    }
}

private val Box.centerX: Float get() = x + w / 2
private val Box.centerY: Float get() = y + h / 2

/**
 * Tracker v1: asociación greedy por IoU + persistencia fail-closed con velocidad constante
 * (CLAUDE.md §5.2, ARCHITECTURE §2 y §3.5).
 *
 * Kotlin puro, sin OpenCV ni Android: se testea con JUnit en el PC. Uso desde un solo hilo.
 * Aún no hay estados ANON/VISIBLE: hasta que existan el gesto o la lista blanca, todos los tracks se tapan.
 */
class Tracker(
    private val iouMin: Float = Config.TRACK_IOU_MIN,
    private val maxAge: Int = Config.TRACK_MAX_AGE,
    private val anonMargin: Float = Config.ANON_MARGIN,
    private val velocitySmoothing: Float = Config.TRACK_VELOCITY_SMOOTHING,
) {
    private val live = ArrayList<Track>()
    private var nextId = 1

    /** Tracks vivos tras el último `update`: los detectados en ese fotograma y los perdidos con `misses ≤ maxAge`. */
    val tracks: List<Track> get() = live

    /**
     * Avanza un fotograma. `detections`: las cajas detectadas en él, en coordenadas del fotograma.
     *
     * Devuelve lo que hay que tapar en este fotograma, con el margen ya aplicado:
     * todas las detecciones ∪ todos los tracks perdidos que siguen vivos.
     */
    fun update(detections: List<Box>): List<Box> {
        // Se asocia contra donde debería estar cada track en este fotograma si sigue a la misma velocidad,
        // no contra su última caja: así una cara rápida o que vuelve tras unos fotogramas perdida
        // conserva su track.
        val predicted = live.map { it.predict(it.misses + 1) }
        val match = greedyIouMatch(predicted, detections, iouMin)
        val taken = BooleanArray(detections.size)
        for ((i, track) in live.withIndex()) {
            track.age++
            val d = match[i]
            if (d >= 0) {
                track.observe(detections[d], velocitySmoothing)
                taken[d] = true
            } else {
                track.misses++
            }
        }
        live.removeAll { it.misses > maxAge }
        for ((d, box) in detections.withIndex()) {
            if (!taken[d]) live += Track(nextId++, box)
        }

        // Qué se tapa (ARCHITECTURE §2). Las detecciones entran tal cual, estén asociadas o no, así que una
        // cara nueva se tapa en el mismo fotograma en que aparece. Los tracks detectados en este fotograma ya
        // están cubiertos por su detección; faltan los perdidos, en su posición predicha.
        val cover = ArrayList<Box>(detections.size + live.size)
        for (d in detections) cover += d.expanded(anonMargin)
        for (track in live) if (track.isLost) cover += coverBox(track)
        return cover
    }

    /** Lo que se tapa de un track: su caja actual (la predicha, si está perdido) con ANON_MARGIN. Siempre del mismo tamaño. */
    fun coverBox(track: Track): Box = track.box.expanded(anonMargin)
}
