package dev.outis.track

import dev.outis.Config
import dev.outis.detect.PlateHit
import dev.outis.detect.PlateKind
import dev.outis.geom.Box
import kotlin.math.hypot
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

/** Una matrícula (o zona probable) que se está tapando, en coordenadas del fotograma actual. */
class PlateTrack internal constructor(val id: Int, box: Box, val kind: PlateKind) {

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
 * Seguimiento de matrículas con flujo óptico (ARCHITECTURE §3.7). Las búsquedas (NanoDet + CNN) llegan desde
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
        for (kind in PlateKind.entries) {
            val trackIdx = live.indices.filter { live[it].kind == kind }
            val hitIdx = hits.indices.filter { hits[it].kind == kind }
            val match = greedyIouMatch(trackIdx.map { live[it].box }, hitIdx.map { boxes[it] }, iouMin)
            val taken = BooleanArray(hitIdx.size)
            for ((k, t) in trackIdx.withIndex()) {
                val track = live[t]
                val m = match[k]
                if (m < 0) {
                    track.missedDetections++
                    continue
                }
                taken[m] = true
                track.box = boxes[hitIdx[m]]
                track.lostFrames = 0
                track.missedDetections = 0
                track.points = cornersNow.find(track.box, maxPoints)
            }
            for ((m, h) in hitIdx.withIndex()) {
                if (taken[m]) continue
                live += PlateTrack(nextId++, boxes[h], kind).also { it.points = cornersNow.find(it.box, maxPoints) }
            }
        }
        live.removeAll { it.missedDetections > maxMissed }
    }

    /** Lo que se tapa de un track: su caja con PLATE_ANON_MARGIN (las zonas ya son holgadas), y más si va sin flujo. */
    fun coverBox(track: PlateTrack): Box {
        val growth = min(lostMaxGrowth, lostGrowth * track.lostFrames)
        return track.box.expanded((if (track.kind == PlateKind.PLATE) anonMargin else 0f) + growth)
    }

    fun covers(): List<Box> = live.map(::coverBox)

    internal class Moved(val box: Box, val points: FloatArray)

    /**
     * Mueve `box` con los puntos que han sobrevivido (`after` sin NaN): el desplazamiento es la mediana de los
     * de los puntos, y la escala, la mediana de cómo cambian las distancias entre parejas de puntos (acotada a
     * FLOW_MAX_SCALE_STEP). La mediana aguanta algún punto mal seguido. Null si quedan menos de FLOW_MIN_POINTS.
     */
    internal fun moveBox(box: Box, before: FloatArray, after: FloatArray): Moved? {
        val valid = (0 until before.size / 2).filter { !after[2 * it].isNaN() && !after[2 * it + 1].isNaN() }
        if (valid.size < minPoints) return null
        val dx = median(valid.map { after[2 * it] - before[2 * it] })
        val dy = median(valid.map { after[2 * it + 1] - before[2 * it + 1] })
        val ratios = ArrayList<Float>()
        for (a in valid.indices) for (b in a + 1 until valid.size) {
            val i = valid[a]
            val j = valid[b]
            val d0 = hypot(before[2 * i] - before[2 * j], before[2 * i + 1] - before[2 * j + 1])
            if (d0 < MIN_PAIR_DISTANCE_PX) continue
            ratios += hypot(after[2 * i] - after[2 * j], after[2 * i + 1] - after[2 * j + 1]) / d0
        }
        val s = if (ratios.isEmpty()) 1f else median(ratios).coerceIn(1f / maxScaleStep, maxScaleStep)
        val cx = box.x + box.w / 2 + dx
        val cy = box.y + box.h / 2 + dy
        val moved = Box(cx - box.w * s / 2, cy - box.h * s / 2, box.w * s, box.h * s)
        val pts = FloatArray(valid.size * 2)
        for ((k, i) in valid.withIndex()) {
            pts[2 * k] = after[2 * i]
            pts[2 * k + 1] = after[2 * i + 1]
        }
        return Moved(moved, pts)
    }

    private companion object {
        /** Parejas de puntos más juntas no sirven para medir la escala (el ruido pesaría demasiado). */
        const val MIN_PAIR_DISTANCE_PX = 2f

        fun median(v: List<Float>): Float {
            val s = v.sorted()
            val n = s.size
            return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2
        }
    }
}

