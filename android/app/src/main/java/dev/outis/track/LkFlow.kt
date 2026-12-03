package dev.outis.track

import dev.outis.Config
import dev.outis.geom.Box
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.hypot

/**
 * Flujo óptico de Lucas-Kanade piramidal (OpenCV) para PlateTracker, sobre el fotograma en gris.
 *
 * - `between(a, b)`: lleva puntos de `a` a `b`. Cada punto se sigue hacia delante y luego de vuelta; si no
 *   vuelve a menos de FLOW_FB_MAX_PX de donde salió (o OpenCV lo da por perdido), se descarta (NaN). Así se
 *   tiran los puntos que se enganchan a otra cosa.
 * - `corners(g)`: esquinas (goodFeaturesToTrack) dentro de una caja de `g`. Una matrícula tiene muchas (los
 *   caracteres). Si salen pocas (poca textura), se completa con una rejilla de 3×3: el flujo de esos puntos
 *   será peor, pero la comprobación de ida y vuelta tira los malos.
 *
 * Uso desde un solo hilo (el de análisis). Crea objetos de OpenCV: construir solo después de cargarlo.
 */
class LkFlow {

    private val window = Size(Config.FLOW_WINDOW.toDouble(), Config.FLOW_WINDOW.toDouble())
    private val criteria = TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 30, 0.01)

    fun between(from: Mat, to: Mat): PointFlow = PointFlow { points -> track(from, to, points) }

    fun corners(gray: Mat): CornerFinder = CornerFinder { box, max -> find(gray, box, max) }

    private fun track(from: Mat, to: Mat, points: FloatArray): FloatArray {
        val n = points.size / 2
        if (n == 0) return FloatArray(0)
        val p0 = MatOfPoint2f(*Array(n) { Point(points[2 * it].toDouble(), points[2 * it + 1].toDouble()) })
        val p1 = MatOfPoint2f()
        val back = MatOfPoint2f()
        val st1 = MatOfByte()
        val st2 = MatOfByte()
        val err1 = MatOfFloat()
        val err2 = MatOfFloat()
        try {
            Video.calcOpticalFlowPyrLK(from, to, p0, p1, st1, err1, window, Config.FLOW_LEVELS, criteria)
            Video.calcOpticalFlowPyrLK(to, from, p1, back, st2, err2, window, Config.FLOW_LEVELS, criteria)
            val out = FloatArray(2 * n) { Float.NaN }
            if (p1.total().toInt() != n || back.total().toInt() != n) return out
            val fwd = p1.toArray()
            val bwd = back.toArray()
            val ok1 = st1.toArray()
            val ok2 = st2.toArray()
            for (i in 0 until n) {
                if (ok1[i].toInt() == 0 || ok2[i].toInt() == 0) continue
                val fb = hypot(bwd[i].x - points[2 * i], bwd[i].y - points[2 * i + 1])
                if (fb > Config.FLOW_FB_MAX_PX) continue
                out[2 * i] = fwd[i].x.toFloat()
                out[2 * i + 1] = fwd[i].y.toFloat()
            }
            return out
        } finally {
            for (m in arrayOf(p0, p1, back, st1, st2, err1, err2)) m.release()
        }
    }

    private fun find(gray: Mat, box: Box, max: Int): FloatArray {
        val r = box.toPixelRect(gray.cols(), gray.rows()) ?: return FloatArray(0)
        val found = ArrayList<Float>()
        if (r.width >= MIN_ROI_PX && r.height >= MIN_ROI_PX) {
            val roi = gray.submat(r.top, r.bottom, r.left, r.right)
            val corners = MatOfPoint()
            try {
                Imgproc.goodFeaturesToTrack(roi, corners, max, QUALITY, MIN_DISTANCE_PX)
                // toArray() de un Mat vacío puede lanzar ("unexpected type or size"), como pasó con MatOfInt.
                if (!corners.empty()) {
                    for (p in corners.toArray()) {
                        found += (r.left + p.x).toFloat()
                        found += (r.top + p.y).toFloat()
                    }
                }
            } finally {
                corners.release()
                roi.release()
            }
        }
        if (found.size / 2 < Config.FLOW_MIN_POINTS * 2) {
            for (gy in 1..3) for (gx in 1..3) {
                found += r.left + r.width * gx / 4f
                found += r.top + r.height * gy / 4f
            }
        }
        return found.toFloatArray()
    }

    private companion object {
        const val QUALITY = 0.01
        const val MIN_DISTANCE_PX = 2.0
        const val MIN_ROI_PX = 4
    }
}
