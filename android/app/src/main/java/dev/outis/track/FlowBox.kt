package dev.outis.track

import dev.outis.geom.Box
import kotlin.math.hypot

/**
 * Mover una caja con el flujo óptico de sus puntos (Kotlin puro). Lo usan las matrículas (PlateTracker) y las
 * caras (FaceFlow).
 */
object FlowBox {

    /** La caja movida y los puntos que han sobrevivido, en coordenadas del fotograma nuevo. */
    class Moved(val box: Box, val points: FloatArray)

    /** Parejas de puntos más juntas no sirven para medir la escala (el ruido pesaría demasiado). */
    private const val MIN_PAIR_DISTANCE_PX = 2f

    /**
     * Mueve `box` con los puntos que han sobrevivido (`after` sin NaN): el desplazamiento es la mediana de los
     * de los puntos, y la escala, la mediana de cómo cambian las distancias entre parejas de puntos (acotada a
     * `maxScaleStep` y su inverso). La mediana aguanta algún punto mal seguido. Null si quedan menos de
     * `minPoints`.
     */
    fun move(box: Box, before: FloatArray, after: FloatArray, minPoints: Int, maxScaleStep: Float): Moved? {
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

    private fun median(v: List<Float>): Float {
        val s = v.sorted()
        val n = s.size
        return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2
    }
}
