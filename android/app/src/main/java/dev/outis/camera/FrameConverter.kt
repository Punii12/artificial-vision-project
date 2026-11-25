package dev.outis.camera

import android.graphics.PixelFormat
import androidx.camera.core.ImageProxy
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat

/**
 * ImageProxy de CameraX → Mat RGBA propio.
 *
 * CameraX ya entrega el fotograma en RGBA y derecho (OUTPUT_IMAGE_FORMAT_RGBA_8888 +
 * setOutputImageRotationEnabled), así que aquí solo se copia y, con la cámara frontal, se espeja.
 * Rotar y espejar ANTES de detectar hace que todo el pipeline trabaje en las mismas coordenadas
 * que lo que se pinta (ARCHITECTURE §3.1).
 *
 * El Mat devuelto se reutiliza: vale hasta la siguiente llamada. Uso desde un solo hilo.
 */
class FrameConverter {

    private var bytes = ByteArray(0)
    private var raw: Mat? = null
    private var mirrored: Mat? = null

    fun toRgba(image: ImageProxy, mirror: Boolean): Mat {
        check(image.format == PixelFormat.RGBA_8888) { "Formato inesperado: ${image.format}" }
        val w = image.width
        val h = image.height
        val plane = image.planes[0]
        val rowBytes = w * 4
        if (bytes.size != rowBytes * h) bytes = ByteArray(rowBytes * h)
        copyRows(plane.buffer, plane.rowStride, rowBytes, h, bytes)

        val rgba = reuse(raw, w, h).also { raw = it }
        rgba.put(0, 0, bytes)
        if (!mirror) return rgba

        val out = reuse(mirrored, w, h).also { mirrored = it }
        Core.flip(rgba, out, 1)
        return out
    }

    private fun reuse(m: Mat?, w: Int, h: Int): Mat {
        if (m != null && m.cols() == w && m.rows() == h) return m
        m?.release()
        return Mat(h, w, CvType.CV_8UC4)
    }
}
