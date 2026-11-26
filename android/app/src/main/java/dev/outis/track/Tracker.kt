package dev.outis.track

import dev.outis.Config
import dev.outis.geom.Box

/** Un track de cara, en coordenadas del fotograma completo. */
class Track internal constructor(val id: Int, box: Box) {

    /** Última caja detectada. Mientras el track está perdido no se mueve (la v1 no predice): lo cubre el margen creciente. */
    var box: Box = box
        internal set

    /** Fotogramas desde que se creó el track. */
    var age = 0
        internal set

    /** Fallos seguidos: fotogramas desde la última detección (0 = detectado en este fotograma). */
    var misses = 0
        internal set

    val isLost: Boolean get() = misses > 0
}

/**
 * Tracker v1: asociación greedy por IoU + persistencia fail-closed (CLAUDE.md §5.2, ARCHITECTURE §2 y §3.5).
 *
 * Kotlin puro, sin OpenCV ni Android: se testea con JUnit en el PC. Uso desde un solo hilo.
 * Aún no hay estados ANON/VISIBLE: hasta que existan el gesto o la lista blanca, todos los tracks se tapan.
 */
class Tracker(
    private val iouMin: Float = Config.TRACK_IOU_MIN,
    private val maxAge: Int = Config.TRACK_MAX_AGE,
    private val anonMargin: Float = Config.ANON_MARGIN,
    private val marginGrowth: Float = Config.TRACK_MARGIN_GROWTH,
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
        val match = greedyIouMatch(live.map { it.box }, detections, iouMin)
        val taken = BooleanArray(detections.size)
        for ((i, track) in live.withIndex()) {
            track.age++
            val d = match[i]
            if (d >= 0) {
                track.box = detections[d]
                track.misses = 0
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
        // están cubiertos por su detección; faltan los perdidos, con su margen creciente.
        val cover = ArrayList<Box>(detections.size + live.size)
        for (d in detections) cover += d.expanded(anonMargin)
        for (track in live) if (track.isLost) cover += coverBox(track)
        return cover
    }

    /** Lo que se tapa de un track: su última caja con ANON_MARGIN más lo que ha crecido mientras está perdido. */
    fun coverBox(track: Track): Box = track.box.expanded(anonMargin + marginGrowth * track.misses)
}
