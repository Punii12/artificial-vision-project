package dev.outis.track

import dev.outis.geom.IntRect
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

// Kotlin puro: se testea con JUnit en el PC.

/**
 * Ventana donde se busca la plantilla de un track perdido (tracker v2): `scale` veces el tamaño de la
 * plantilla (tw × th), centrada en (cx, cy), la posición predicha, y recortada a la imagen imgW × imgH.
 *
 * Devuelve null si, recortada, la plantilla ya no cabe dentro (no hay ninguna posición que probar).
 */
fun nccSearchRect(cx: Float, cy: Float, tw: Int, th: Int, scale: Float, imgW: Int, imgH: Int): IntRect? {
    val w = (tw * scale).roundToInt()
    val h = (th * scale).roundToInt()
    val left = max(0, (cx - w / 2f).roundToInt())
    val top = max(0, (cy - h / 2f).roundToInt())
    val right = min(imgW, (cx - w / 2f).roundToInt() + w)
    val bottom = min(imgH, (cy - h / 2f).roundToInt() + h)
    return if (right - left >= tw && bottom - top >= th) IntRect(left, top, right, bottom) else null
}
