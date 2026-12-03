package dev.outis.detect

import dev.outis.geom.Box
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

// Kotlin puro: se testea con JUnit en el PC. Gemelo de lab/anon/nanodet.py (caso compartido en los tests).

/** Cómo se metió una imagen en la entrada cuadrada de NanoDet: escala y bandas (px de la entrada). */
data class Letterbox(val scale: Float, val left: Int, val top: Int, val width: Int, val height: Int)

/** Un vehículo: caja, puntuación y clase de COCO. */
data class Vehicle(val box: Box, val score: Float, val cls: Int)

/**
 * NanoDet-Plus (opencv_zoo): preproceso y decodificación sin OpenCV. La red está en CarDetector.
 *
 * Salida, por nivel (pasos 8, 16 y 32): por cada punto de la rejilla (en orden de filas), las puntuaciones de
 * las 80 clases de COCO (ya con sigmoide) y las distancias a los 4 lados (izquierdo, superior, derecho,
 * inferior), cada una como una distribución sobre 0…REG_MAX pasos. La distancia es su esperanza, por el paso.
 */
object NanoDet {
    val STRIDES = intArrayOf(8, 16, 32)
    const val REG_MAX = 7
    const val NUM_CLASSES = 80

    /** Coche, moto, autobús y camión (índices de COCO). */
    val VEHICLE_CLASSES = intArrayOf(2, 3, 5, 7)

    /** Media y desviación de NanoDet, en orden BGR. */
    val MEAN = doubleArrayOf(103.53, 116.28, 123.675)
    val STD = doubleArrayOf(57.375, 57.12, 58.395)

    /** Puntuaciones (n × 80) y distancias (n × 4·(REG_MAX+1)) de un nivel. */
    class Level(val stride: Int, val scores: FloatArray, val distances: FloatArray)

    /** Para meter w×h en side×side sin deformarla: reducida a width×height y centrada. */
    fun letterbox(w: Int, h: Int, side: Int): Letterbox {
        val scale = side.toFloat() / max(w, h)
        val nw = (w * scale).roundToInt()
        val nh = (h * scale).roundToInt()
        return Letterbox(scale, (side - nw) / 2, (side - nh) / 2, nw, nh)
    }

    /** Punto de la rejilla de la celda `index` (en orden de filas) de un nivel. */
    fun anchor(side: Int, stride: Int, index: Int): Pair<Float, Float> {
        val n = side / stride
        val c = 0.5f * (stride - 1)
        return Pair((index % n) * stride + c, (index / n) * stride + c)
    }

    /** Vehículos con puntuación ≥ `threshold`, en px de la entrada, sin NMS. */
    fun decode(levels: List<Level>, side: Int, classes: IntArray, threshold: Float): List<Vehicle> {
        val bins = REG_MAX + 1
        val out = ArrayList<Vehicle>()
        val probs = FloatArray(bins)
        for (level in levels) {
            val n = (side / level.stride).let { it * it }
            require(level.scores.size == n * NUM_CLASSES && level.distances.size == n * 4 * bins) {
                "Nivel de paso ${level.stride} con un tamaño inesperado"
            }
            for (i in 0 until n) {
                var best = -1
                var score = 0f
                for (c in classes) {
                    val s = level.scores[i * NUM_CLASSES + c]
                    if (best < 0 || s > score) {
                        best = c
                        score = s
                    }
                }
                if (score < threshold) continue
                val d = FloatArray(4) { side4 ->
                    // Esperanza de la distribución (softmax estable) sobre 0…REG_MAX, por el paso.
                    val base = (i * 4 + side4) * bins
                    var m = Float.NEGATIVE_INFINITY
                    for (k in 0 until bins) m = max(m, level.distances[base + k])
                    var sum = 0f
                    for (k in 0 until bins) {
                        probs[k] = exp(level.distances[base + k] - m)
                        sum += probs[k]
                    }
                    var e = 0f
                    for (k in 0 until bins) e += k * probs[k] / sum
                    e * level.stride
                }
                val (px, py) = anchor(side, level.stride, i)
                out += Vehicle(Box(px - d[0], py - d[1], d[0] + d[2], d[1] + d[3]), score, best)
            }
        }
        return out
    }

    /** Caja de la entrada de la red → px de la imagen original (imageW × imageH), recortada a la imagen. */
    fun unletterbox(box: Box, lb: Letterbox, imageW: Int, imageH: Int): Box {
        fun cx(v: Float) = min(max((v - lb.left) / lb.scale, 0f), imageW.toFloat())
        fun cy(v: Float) = min(max((v - lb.top) / lb.scale, 0f), imageH.toFloat())
        val x0 = cx(box.x)
        val y0 = cy(box.y)
        return Box(x0, y0, cx(box.right) - x0, cy(box.bottom) - y0)
    }
}
