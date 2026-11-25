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
