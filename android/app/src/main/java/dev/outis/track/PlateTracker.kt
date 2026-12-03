package dev.outis.track

import dev.outis.Config
import dev.outis.detect.PlateHit
import dev.outis.geom.Box
import kotlin.math.min

/**
 * Flujo óptico entre dos fotogramas: para cada punto (x0, y0, x1, y1, …) del primero, dónde está en el segundo,
 * o NaN si se ha perdido. La implementación con OpenCV (Lucas-Kanade) es LkFlow; en los tests, una falsa.
 */
fun interface PointFlow {
    fun track(points: FloatArray): FloatArray
}

/** Esquinas (x0, y0, …) dentro de una caja de un fotograma, como mucho `max`. */
fun interface CornerFinder {
    fun find(box: Box, max: Int): FloatArray
}

/** Una matrícula que se está tapando, en coordenadas del fotograma actual. */
class PlateTrack internal constructor(val id: Int, box: Box) {

    /** Dónde está ahora: la última detección, movida fotograma a fotograma con el flujo de sus puntos. */
    var box: Box = box
        internal set

    /** Puntos que se siguen (x0, y0, …), en coordenadas del fotograma actual. */
    internal var points: FloatArray = FloatArray(0)

    /** Fotogramas seguidos en los que el flujo no ha valido (0 = se ha movido con el flujo en este). */
    var lostFrames = 0
        internal set

    /** Búsquedas seguidas que no la han vuelto a encontrar. */
    var missedDetections = 0
        internal set

    val pointCount: Int get() = points.size / 2
}

/**
 * Seguimiento de matrículas con flujo óptico (ARCHITECTURE §3.7). Las búsquedas (la CNN) llegan desde
 * otro hilo, unas pocas veces por segundo y con retraso; entre una y otra, cada caja se mueve con sus puntos
 * en CADA fotograma, así que sigue a la matrícula aunque se muevan el coche o el móvil.
 *
 * Fail-closed:
 * - si el flujo falla, la máscara crece FLOW_LOST_GROWTH por fotograma y el track aguanta FLOW_MAX_LOST;
 * - si una búsqueda no la encuentra (desenfocada, tapada…), aguanta PLATE_MAX_MISSED_DETECTIONS búsquedas;
 * - si una detección no se puede traer hasta el fotograma actual, se tapa con FLOW_FORWARD_FAIL_MARGIN de más.
 * Las matrículas nunca se destapan (no hay VISIBLE para ellas).
 *
 * Kotlin puro, sin OpenCV: se testea con JUnit en el PC. Uso desde un solo hilo (el de análisis).
 */
class PlateTracker(
    private val maxPoints: Int = Config.FLOW_MAX_POINTS,
    private val reseedBelow: Int = Config.FLOW_RESEED_BELOW,
    private val minPoints: Int = Config.FLOW_MIN_POINTS,
    private val maxScaleStep: Float = Config.FLOW_MAX_SCALE_STEP,
    private val maxLost: Int = Config.FLOW_MAX_LOST,
    private val lostGrowth: Float = Config.FLOW_LOST_GROWTH,
    private val lostMaxGrowth: Float = Config.FLOW_LOST_MAX_GROWTH,
    private val forwardFailMargin: Float = Config.FLOW_FORWARD_FAIL_MARGIN,
    private val iouMin: Float = Config.PLATE_TRACK_IOU_MIN,
    private val maxMissed: Int = Config.PLATE_MAX_MISSED_DETECTIONS,
    private val anonMargin: Float = Config.PLATE_ANON_MARGIN,
) {
    private val live = ArrayList<PlateTrack>()
    private var nextId = 1

    val tracks: List<PlateTrack> get() = live

    fun clear() = live.clear()

    /**
     * Avanza un fotograma: `flow` lleva puntos del fotograma anterior a este, y `corners` busca esquinas en
     * este (para reponer los puntos que se pierden).
     */
    fun step(flow: PointFlow, corners: CornerFinder) {
        for (track in live) {
            val moved = if (track.pointCount > 0) moveBox(track.box, track.points, flow.track(track.points)) else null
            if (moved != null) {
                track.box = moved.box
                track.points = moved.points
                track.lostFrames = 0
            } else {
                // Sin flujo no sabemos adónde ha ido: la caja se queda y su máscara crece (coverBox).
                track.lostFrames++
                track.points = FloatArray(0)
            }
            if (track.pointCount < reseedBelow) track.points = corners.find(track.box, maxPoints)
        }
        live.removeAll { it.lostFrames > maxLost }
    }

    /**
     * Ha llegado una búsqueda hecha sobre un fotograma anterior: `hits` en coordenadas de ese fotograma.
     * `forward` lleva puntos de ese fotograma a este; `cornersThen` y `cornersNow` buscan esquinas en uno y otro.
     * Llamar después de `step` en el mismo fotograma.
     */
    fun detected(hits: List<PlateHit>, forward: PointFlow, cornersThen: CornerFinder, cornersNow: CornerFinder) {
        val boxes = hits.map { hit ->
            val pts = cornersThen.find(hit.box, maxPoints)
            moveBox(hit.box, pts, forward.track(pts))?.box ?: hit.box.expanded(forwardFailMargin)
        }
        val match = greedyIouMatch(live.map { it.box }, boxes, iouMin)
        val taken = BooleanArray(boxes.size)
        for ((k, track) in live.withIndex()) {
            val m = match[k]
            if (m < 0) {
                track.missedDetections++
                continue
            }
            taken[m] = true
            track.box = boxes[m]
            track.lostFrames = 0
            track.missedDetections = 0
            track.points = cornersNow.find(track.box, maxPoints)
        }
        live.removeAll { it.missedDetections > maxMissed }
        for ((m, box) in boxes.withIndex()) {
            if (!taken[m]) live += PlateTrack(nextId++, box).also { it.points = cornersNow.find(it.box, maxPoints) }
        }
    }

    /** Lo que se tapa de un track: su caja con PLATE_ANON_MARGIN, y más si va sin flujo. */
    fun coverBox(track: PlateTrack): Box =
        track.box.expanded(anonMargin + min(lostMaxGrowth, lostGrowth * track.lostFrames))

    fun covers(): List<Box> = live.map(::coverBox)

    internal fun moveBox(box: Box, before: FloatArray, after: FloatArray): FlowBox.Moved? =
        FlowBox.move(box, before, after, minPoints, maxScaleStep)
}

