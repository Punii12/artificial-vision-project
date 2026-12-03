package dev.outis.detect

import dev.outis.geom.Box
import kotlin.math.exp

// Kotlin puro: se testea con JUnit en el PC. Gemelo de lab/anon/centernet.py::decode (mismos casos de test).

/**
 * Decodifica la salida de la CNN de matrículas (CenterNet, lab/train/plate_cnn.py) en cajas.
 *
 * En una rejilla de `w` × `h` celdas de `stride` px: `heat` (h·w), `size` y `offset` (2·h·w, primero el canal
 * x y luego el y, cada uno por filas). Un centro es un máximo local en 3×3 del heatmap con valor ≥ `threshold`
 * (no hace falta NMS). La caja: centro = (celda + offset) · stride, lado = exp(size) · stride.
 * Devuelve las cajas (en píxeles de la entrada de la red) y su puntuación, de mayor a menor.
 */
fun decodeCenterNet(
    heat: FloatArray, size: FloatArray, offset: FloatArray, w: Int, h: Int,
    stride: Int, threshold: Float, maxDetections: Int,
): List<Detection> {
    require(heat.size == w * h && size.size == 2 * w * h && offset.size == 2 * w * h) { "Tamaños de la salida" }
    val peaks = ArrayList<Int>()
    for (y in 0 until h) {
        for (x in 0 until w) {
            val v = heat[y * w + x]
            if (v < threshold) continue
            var isMax = true
            for (dy in -1..1) for (dx in -1..1) {
                val nx = x + dx
                val ny = y + dy
                if (nx in 0 until w && ny in 0 until h && heat[ny * w + nx] > v) isMax = false
            }
            if (isMax) peaks += y * w + x
        }
    }
    val plane = w * h
    return peaks.sortedByDescending { heat[it] }   // estable: con empate, en orden de lectura
        .take(maxDetections)
        .map { i ->
            val x = i % w
            val y = i / w
            val cx = (x + offset[i]) * stride
            val cy = (y + offset[plane + i]) * stride
            val bw = exp(size[i]) * stride
            val bh = exp(size[plane + i]) * stride
            Detection(Box(cx - bw / 2, cy - bh / 2, bw, bh), heat[i], landmarks = null)
        }
}
