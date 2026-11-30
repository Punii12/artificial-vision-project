package dev.outis.camera

import kotlin.math.abs
import kotlin.math.min

// Kotlin puro, sin Android: se testea con JUnit en el PC.

/**
 * Giro físico del móvil, en cuartos de vuelta: cuánto está girado en sentido horario respecto a la
 * vertical normal (ARCHITECTURE §3.1).
 *
 * La interfaz está fija en vertical, así que CameraX siempre entrega el fotograma como si el móvil
 * estuviera en vertical. Con el móvil en horizontal, las caras llegarían al detector tumbadas 90°, y
 * YuNet casi no las detecta. Con este giro, FrameConverter endereza el fotograma antes de detectar y
 * SurfaceRenderer lo deshace al pintarlo en la pantalla.
 */
object DeviceRotation {

    /**
     * Cuarto de vuelta (0, 90, 180 o 270) que corresponde a `orientation`, en grados como los da
     * OrientationEventListener: 0 = vertical normal, 90 = el lado izquierdo arriba (girado 90° en sentido
     * horario), etc.
     *
     * Histéresis: se cambia de `current` solo cuando el ángulo se aleja más de 45° + `hysteresis` de él,
     * para que no salte de un giro a otro con el móvil inclinado justo en medio.
     * Con `orientation` < 0 (ORIENTATION_UNKNOWN: el móvil está plano) se queda en `current`.
     */
    fun quarterTurn(orientation: Int, current: Int, hysteresis: Int): Int {
        if (orientation < 0) return current
        if (angularDistance(orientation, current) <= QUADRANT_HALF + hysteresis) return current
        return (orientation + QUADRANT_HALF) / QUADRANT % TURNS * QUADRANT
    }

    /** Distancia entre dos ángulos, en [0, 180]. */
    fun angularDistance(a: Int, b: Int): Int {
        val d = abs(a - b) % FULL
        return min(d, FULL - d)
    }

    private const val FULL = 360
    private const val QUADRANT = 90
    private const val QUADRANT_HALF = 45
    private const val TURNS = 4
}
