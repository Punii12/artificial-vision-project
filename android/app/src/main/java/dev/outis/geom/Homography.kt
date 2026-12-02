package dev.outis.geom

import kotlin.math.abs

// Kotlin puro, sin OpenCV ni Android: se testea con JUnit en el PC.
// `map` es lab/anon/orb_homography.py::apply_homography (mismos casos de test).

/**
 * Homografía 3×3 (fila a fila) que lleva puntos de un fotograma al siguiente: el movimiento de la cámara
 * (tracker v3, track/CameraMotion). [x', y', w'] = H · [x, y, 1], y se divide entre w'.
 */
class Homography(private val m: DoubleArray) {

    init {
        require(m.size == 9) { "Una homografía son 9 números" }
    }

    fun map(x: Double, y: Double): Pair<Double, Double> {
        val w = m[6] * x + m[7] * y + m[8]
        return Pair((m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w)
    }

    /** La caja, movida para que su centro vaya donde H lleva el centro. El tamaño no cambia (CLAUDE.md §5.2). */
    fun moveBox(b: Box): Box {
        val (cx, cy) = map((b.x + b.w / 2).toDouble(), (b.y + b.h / 2).toDouble())
        return b.copy(x = (cx - b.w / 2).toFloat(), y = (cy - b.h / 2).toFloat())
    }

    /**
     * La misma homografía para otras coordenadas: si H se ha estimado en una imagen reducida, con
     * x_reducida = sx · x e y_reducida = sy · y, en el fotograma es S⁻¹ · H · S, con S = diag(sx, sy, 1).
     */
    fun rescaled(sx: Double, sy: Double): Homography {
        val s = doubleArrayOf(sx, sy, 1.0)
        return Homography(DoubleArray(9) { k -> m[k] * s[k % 3] / s[k / 3] })
    }

    /**
     * ¿Puede ser el movimiento de una cámara entre dos fotogramas seguidos? No si da la vuelta a la imagen o
     * la escala mucho (det de la parte lineal lejos de 1), ni si tiene mucha perspectiva. Como
     * lab/anon/orb_homography.py::is_plausible; `maxPerspective` va en las coordenadas en que se estimó.
     */
    fun isPlausible(maxScaleChange: Double, maxPerspective: Double): Boolean {
        if (m.any { !it.isFinite() } || abs(m[8]) < 1e-12) return false
        val n = DoubleArray(9) { m[it] / m[8] }
        val det = n[0] * n[4] - n[1] * n[3]
        return abs(det - 1) <= maxScaleChange && abs(n[6]) <= maxPerspective && abs(n[7]) <= maxPerspective
    }

    companion object {
        val IDENTITY = Homography(doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    }
}
