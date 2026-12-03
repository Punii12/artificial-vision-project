package dev.outis.track

import dev.outis.Config
import dev.outis.geom.Box

/**
 * Caras seguidas con flujo óptico (CLAUDE.md §5.2, ARCHITECTURE §3.5d). YuNet solo se ejecuta cada
 * FACE_DETECT_EVERY fotogramas; en los demás, y cuando YuNet pierde una cara, cada track se mueve con el flujo
 * de Lucas-Kanade de sus puntos (esquinas dentro de su caja: ojos, cejas, boca…).
 *
 * Es un Relocalizer para Tracker, como la NCC (v2): el tracker le pregunta por los tracks que no tienen
 * detección en el fotograma. Uso, por fotograma:
 * 1. `begin(flujo del anterior a este)`;
 * 2. `tracker.update(…, relocalizer = este)`, que llama a `find` para cada track sin detección;
 * 3. `end(tracks, esquinas de este)`: guarda la caja de cada track y repone sus puntos (siempre que lo ha
 *    detectado YuNet; si no, cuando le quedan pocos).
 * Si algún track no se ha podido seguir, `failed` lo dice: el Pipeline ejecuta YuNet en el fotograma siguiente
 * en vez de esperar (fail-closed). Mientras, ese track sigue a velocidad constante, como en el v1.
 *
 * Kotlin puro: el flujo y las esquinas llegan como funciones (LkFlow en la app; falsas en los tests).
 */
class FaceFlow(
    private val maxPoints: Int = Config.FLOW_MAX_POINTS,
    private val reseedBelow: Int = Config.FLOW_RESEED_BELOW,
    private val minPoints: Int = Config.FLOW_MIN_POINTS,
    private val maxScaleStep: Float = Config.FLOW_MAX_SCALE_STEP,
) : Relocalizer {

    /** Puntos de cada track (por id), en el fotograma anterior. */
    private val points = HashMap<Int, FloatArray>()

    /** Caja de cada track en el fotograma anterior. */
    private val boxes = HashMap<Int, Box>()

    private var flow: PointFlow? = null

    /** Los puntos de los tracks de `prepare`, ya llevados a este fotograma (todos con una sola llamada). */
    private val tracked = HashMap<Int, FloatArray>()

    /** En este fotograma, algún track no se ha podido seguir con el flujo: conviene ejecutar YuNet en el siguiente. */
    var failed = false
        private set

    /** Empieza un fotograma: `flow` lleva puntos del anterior a este, o null si no hay anterior (o cambió su tamaño). */
    fun begin(flow: PointFlow?) {
        this.flow = flow
        tracked.clear()
        failed = false
    }

    /** Los puntos de todos los tracks por los que va a preguntar el tracker, con UNA llamada al flujo (`trackAll`). */
    override fun prepare(trackIds: List<Int>) {
        tracked.clear()
        val f = flow ?: return
        val ids = trackIds.filter { points[it]?.isNotEmpty() == true }
        val after = f.trackAll(ids.map { points.getValue(it) })
        for ((k, id) in ids.withIndex()) tracked[id] = after[k]
    }

    override fun find(trackId: Int, predicted: Box): Box? {
        val f = flow
        val pts = points[trackId]
        val box = boxes[trackId]
        if (f == null || pts == null || box == null || pts.isEmpty()) {
            failed = true
            return null
        }
        // Sin `prepare` (no pasa con Tracker), de uno en uno.
        val after = tracked.remove(trackId) ?: f.track(pts)
        val moved = FlowBox.move(box, pts, after, minPoints, maxScaleStep)
        if (moved == null) {
            failed = true
            points.remove(trackId)
            return null
        }
        points[trackId] = moved.points
        return moved.box
    }

    /** Acaba el fotograma, después de `tracker.update`. `corners` busca esquinas en este fotograma. */
    fun end(tracks: List<Track>, corners: CornerFinder) {
        val alive = tracks.mapTo(HashSet()) { it.id }
        points.keys.retainAll(alive)
        boxes.keys.retainAll(alive)
        for (t in tracks) {
            val pts = points[t.id]
            // Puntos nuevos si YuNet lo ha detectado (caja fresca), si el flujo no lo ha encontrado (va a velocidad
            // constante: lo mejor que hay) o si le quedan pocos.
            if (!t.isLost || t.sinceMeasured > 0 || pts == null || pts.size / 2 < reseedBelow) {
                points[t.id] = corners.find(t.box, maxPoints)
            }
            boxes[t.id] = t.box
        }
    }

    fun clear() {
        points.clear()
        boxes.clear()
        tracked.clear()
        flow = null
        failed = false
    }
}
