package dev.outis.anonymize

import dev.outis.Config
import dev.outis.geom.Geometry
import dev.outis.geom.IntRect
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Pixelado = media por bloques (box filter, tema 2). Equivale a lab/anon/pixelate.py::pixelate,
 * que lo calcula a mano con NumPy.
 *
 * Aquí se hace con dos resize: reducir con INTER_AREA (cada píxel pequeño es la media de su bloque)
 * y volver a ampliar con INTER_NEAREST (cada bloque queda de un solo color).
 * Usa un Mat temporal propio: un Pixelator por hilo.
 */
class Pixelator(
    private val blocks: Int = Config.PIXELATE_BLOCKS,
    private val minBlock: Float = Config.PIXELATE_MIN_BLOCK_PX,
) {

    private val small = Mat()

    /** Pixela EN SITIO la región `r` de `image`. */
    fun pixelate(image: Mat, r: IntRect) {
        val roi = image.submat(r.top, r.bottom, r.left, r.right)
        try {
            val n = Geometry.blockCounts(r.width, r.height, blocks, minBlock)
            Imgproc.resize(roi, small, Size(n.width.toDouble(), n.height.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            // `roi` ya tiene el tamaño y el tipo de salida, así que resize escribe directamente
            // en los píxeles de `image` (roi es una vista, no una copia).
            Imgproc.resize(small, roi, roi.size(), 0.0, 0.0, Imgproc.INTER_NEAREST)
        } finally {
            roi.release()
        }
    }
}
