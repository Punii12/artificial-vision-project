package dev.outis.geom

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

// Kotlin puro, sin OpenCV ni Android: se testea con JUnit en el PC.
// Gemelo de lab/anon/boxes.py (mismas fórmulas y mismos casos de test).

/** Caja en coordenadas continuas de píxel (origen arriba a la izquierda). */
data class Box(val x: Float, val y: Float, val w: Float, val h: Float) {
    val right: Float get() = x + w
    val bottom: Float get() = y + h

    fun scaled(sx: Float, sy: Float) = Box(x * sx, y * sy, w * sx, h * sy)

    /** Amplía cada lado `margin` veces el tamaño de la caja: 0,25 → 1,5× de ancho y de alto. */
    fun expanded(margin: Float) =
        Box(x - margin * w, y - margin * h, w * (1 + 2 * margin), h * (1 + 2 * margin))

    /** Intersección sobre unión, en [0, 1]. 0 si no se solapan (tocarse por un borde no cuenta). */
    fun iou(other: Box): Float {
        val iw = min(right, other.right) - max(x, other.x)
        val ih = min(bottom, other.bottom) - max(y, other.y)
        if (iw <= 0f || ih <= 0f) return 0f
        val inter = iw * ih
        return inter / (w * h + other.w * other.h - inter)
    }

    /**
     * Rectángulo de píxeles que contiene la caja, recortado a la imagen. Se redondea HACIA FUERA
     * para no dejar nunca medio píxel de cara sin tapar. Devuelve null si queda vacío.
     */
    fun toPixelRect(imageW: Int, imageH: Int): IntRect? {
        val left = max(0, floor(x).toInt())
        val top = max(0, floor(y).toInt())
        val right = min(imageW, ceil(right).toInt())
        val bottom = min(imageH, ceil(bottom).toInt())
        return if (right > left && bottom > top) IntRect(left, top, right, bottom) else null
    }
}

/** Rectángulo de píxeles [left, right) × [top, bottom). */
data class IntRect(val left: Int, val top: Int, val right: Int, val bottom: Int) {
    val width: Int get() = right - left
    val height: Int get() = bottom - top
}

data class IntSize(val width: Int, val height: Int)

object Geometry {

    /** Tamaño de la imagen de detección: el lado largo pasa a `longSide` y se conserva la proporción. Nunca amplía. */
    fun detectionSize(frameW: Int, frameH: Int, longSide: Int): IntSize {
        val scale = min(1f, longSide.toFloat() / max(frameW, frameH))
        return IntSize(max(1, (frameW * scale).roundToInt()), max(1, (frameH * scale).roundToInt()))
    }

    /**
     * Número de bloques (en x e y) para pixelar un rectángulo w×h con bloques aproximadamente cuadrados
     * y `blocks` bloques en el lado largo. Nunca más bloques que píxeles.
     *
     * Si así los bloques medirían menos de `minBlock` píxeles (caras lejanas), se usan bloques de
     * `minBlock` y, por tanto, menos bloques: el pixelado se hace más grueso, nunca más fino.
     */
    fun blockCounts(w: Int, h: Int, blocks: Int, minBlock: Float): IntSize {
        val block = max(max(w, h).toFloat() / blocks, minBlock)
        return IntSize(
            (w / block).roundToInt().coerceIn(1, w),
            (h / block).roundToInt().coerceIn(1, h),
        )
    }

    /** Dónde dibujar una imagen srcW×srcH dentro de dstW×dstH, entera, sin deformarla y centrada. */
    fun fitCenter(srcW: Int, srcH: Int, dstW: Int, dstH: Int): IntRect {
        val scale = min(dstW.toFloat() / srcW, dstH.toFloat() / srcH)
        val w = (srcW * scale).roundToInt()
        val h = (srcH * scale).roundToInt()
        val left = (dstW - w) / 2
        val top = (dstH - h) / 2
        return IntRect(left, top, left + w, top + h)
    }
}
