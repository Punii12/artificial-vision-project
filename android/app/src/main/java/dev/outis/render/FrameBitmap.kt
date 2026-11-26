package dev.outis.render

import android.graphics.Bitmap
import androidx.core.graphics.createBitmap
import org.opencv.android.Utils
import org.opencv.core.Mat

/**
 * Mat RGBA ya anonimizado → Bitmap. Se convierte una sola vez por fotograma: el mismo bitmap va a la
 * pantalla (SurfaceRenderer) y a la grabación (Recorder), así que en el vídeo queda lo mismo que se ve.
 *
 * El bitmap se reutiliza: vale hasta la siguiente llamada. Uso desde un solo hilo (el de análisis).
 */
class FrameBitmap {

    private var bitmap: Bitmap? = null

    fun from(rgba: Mat): Bitmap {
        val w = rgba.cols()
        val h = rgba.rows()
        val bmp = bitmap?.takeIf { it.width == w && it.height == h }
            ?: createBitmap(w, h, Bitmap.Config.ARGB_8888).also { bitmap = it }
        Utils.matToBitmap(rgba, bmp)
        return bmp
    }
}
