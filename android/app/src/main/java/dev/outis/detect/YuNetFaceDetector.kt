package dev.outis.detect

import dev.outis.Config
import dev.outis.geom.Box
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.objdetect.FaceDetectorYN

/**
 * Detector por defecto: YuNet (CNN), con FaceDetectorYN de OpenCV.
 * Es el mismo modelo y el mismo OpenCV que usa lab/explore/yunet_webcam.py.
 *
 * No es seguro entre hilos: se usa solo desde el hilo de análisis. `scoreThreshold` sí
 * se puede cambiar desde la interfaz; se aplica en la siguiente detección.
 */
class YuNetFaceDetector(modelPath: String) : FaceDetector {

    @Volatile
    var scoreThreshold: Float = Config.YUNET_SCORE_THRESHOLD

    private var appliedThreshold = scoreThreshold
    private var inputW = DEFAULT_INPUT_W
    private var inputH = DEFAULT_INPUT_H
    private val net = FaceDetectorYN.create(
        modelPath, "", Size(inputW.toDouble(), inputH.toDouble()),
        appliedThreshold, Config.YUNET_NMS_THRESHOLD, Config.YUNET_TOP_K,
    )
    private val faces = Mat()

    override fun detect(bgr: Mat): List<Detection> {
        if (bgr.cols() != inputW || bgr.rows() != inputH) {
            inputW = bgr.cols()
            inputH = bgr.rows()
            net.setInputSize(Size(inputW.toDouble(), inputH.toDouble()))
        }
        val threshold = scoreThreshold
        if (threshold != appliedThreshold) {
            net.setScoreThreshold(threshold)
            appliedThreshold = threshold
        }

        net.detect(bgr, faces)
        val n = faces.rows()
        if (n == 0) return emptyList()
        // Si el formato de salida no es el esperado, mejor fallar (y no pintar el fotograma)
        // que interpretar mal las cajas y dejar caras sin tapar.
        check(faces.cols() == COLS && faces.type() == CvType.CV_32F) { "Salida de YuNet inesperada: $faces" }

        val data = FloatArray(n * COLS)
        faces.get(0, 0, data)
        return List(n) { i ->
            val o = i * COLS
            Detection(
                box = Box(data[o], data[o + 1], data[o + 2], data[o + 3]),
                score = data[o + 14],
                landmarks = data.copyOfRange(o + 4, o + 14),
            )
        }
    }

    private companion object {
        /** Cada fila: x, y, w, h, 5 puntos (x, y) y la puntuación. */
        const val COLS = 15
        const val DEFAULT_INPUT_W = 320
        const val DEFAULT_INPUT_H = 240
    }
}
