package dev.outis.detect

import dev.outis.geom.Box
import org.opencv.core.Mat

/** Cualquier detector de caras de la app (YuNet; más adelante, el modo clásico Haar ∪ HOG). */
interface FaceDetector {
    /** Caras en `bgr` (imagen BGR de 8 bits), con las cajas en coordenadas de `bgr`. */
    fun detect(bgr: Mat): List<Detection>
}

/**
 * Una cara detectada. `landmarks` son 5 puntos (x, y) en este orden: ojo derecho, ojo izquierdo,
 * nariz, comisura derecha y comisura izquierda de la boca. Null si el detector no los da.
 */
class Detection(val box: Box, val score: Float, val landmarks: FloatArray?)

/** La detección con la caja y los puntos (x, y) escalados: de la imagen de detección al fotograma, por ejemplo. */
fun Detection.scaled(sx: Float, sy: Float): Detection {
    if (sx == 1f && sy == 1f) return this
    val lm = landmarks?.let { p -> FloatArray(p.size) { i -> if (i % 2 == 0) p[i] * sx else p[i] * sy } }
    return Detection(box.scaled(sx, sy), score, lm)
}
