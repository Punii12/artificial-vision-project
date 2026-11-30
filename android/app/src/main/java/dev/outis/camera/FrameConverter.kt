package dev.outis.camera

import android.graphics.PixelFormat
import androidx.camera.core.ImageProxy
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat

/**
 * ImageProxy de CameraX → Mat RGBA propio.
 *
 * CameraX ya entrega el fotograma en RGBA y derecho para el móvil en vertical (OUTPUT_IMAGE_FORMAT_RGBA_8888 +
 * setOutputImageRotationEnabled). Aquí se copia; con la cámara frontal se espeja; y, si el móvil está
 * girado (`rotation`, de DeviceRotation), se gira para que el mundo quede derecho: si no, en horizontal
 * las caras llegan al detector tumbadas y YuNet casi no las ve.
 * Rotar y espejar ANTES de detectar hace que todo el pipeline trabaje en las mismas coordenadas (ARCHITECTURE §3.1).
 *
 * El Mat devuelto se reutiliza: vale hasta la siguiente llamada. Uso desde un solo hilo.
 *
 * ⚠ Ningún Mat se crea en el constructor: MainActivity construye este objeto ANTES de cargar OpenCV
 * (OpenCVLoader.initLocal, en onCreate), y `Mat()` llama a código nativo: la app se cerraría al abrirse.
 */
class FrameConverter {

    private var bytes = ByteArray(0)
    private var raw: Mat? = null
    private var mirrored: Mat? = null
    private var rotated: Mat? = null

    /** `rotation`: giro horario del móvil (0, 90, 180 o 270). El fotograma se gira lo mismo para enderezarlo. */
    fun toRgba(image: ImageProxy, mirror: Boolean, rotation: Int): Mat {
        check(image.format == PixelFormat.RGBA_8888) { "Formato inesperado: ${image.format}" }
        val w = image.width
        val h = image.height
        val plane = image.planes[0]
        val rowBytes = w * 4
        if (bytes.size != rowBytes * h) bytes = ByteArray(rowBytes * h)
        copyRows(plane.buffer, plane.rowStride, rowBytes, h, bytes)

        val rgba = reuse(raw, w, h).also { raw = it }
        rgba.put(0, 0, bytes)

        var out = rgba
        if (mirror) {
            // Primero el espejo y luego el giro: así el espejo de la cámara frontal queda siempre
            // izquierda ↔ derecha del mundo, sostengas el móvil como lo sostengas.
            out = reuse(mirrored, w, h).also { mirrored = it }
            Core.flip(rgba, out, 1)
        }
        val code = rotateCode(rotation) ?: return out
        // Core.rotate le da a `turned` el tamaño que toque (ancho y alto cambiados si el giro es de 90°).
        val turned = rotated ?: Mat().also { rotated = it }
        Core.rotate(out, turned, code)
        return turned
    }

    /** Móvil girado `rotation` grados en sentido horario → el mundo aparece girado al revés en el fotograma. */
    private fun rotateCode(rotation: Int): Int? = when (rotation) {
        90 -> Core.ROTATE_90_CLOCKWISE
        180 -> Core.ROTATE_180
        270 -> Core.ROTATE_90_COUNTERCLOCKWISE
        else -> null
    }

    private fun reuse(m: Mat?, w: Int, h: Int): Mat {
        if (m != null && m.cols() == w && m.rows() == h) return m
        m?.release()
        return Mat(h, w, CvType.CV_8UC4)
    }
}
