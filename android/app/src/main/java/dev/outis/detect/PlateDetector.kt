package dev.outis.detect

import dev.outis.Config
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.dnn.Dnn

/**
 * La CNN de matrículas (CenterNet sobre MobileNetV3-small, entrenada con UC3M-LP y negativos de COCO en
 * lab/train/plate_cnn.py y exportada a ONNX), con OpenCV DNN, como YuNet.
 *
 * Entrada: una imagen RGB de cualquier tamaño (el recorte de un vehículo o el fotograma reducido; ver
 * PlateFinder). La red recibe RGB en 0–255 (normaliza ella misma) y pide lados múltiplos de 32: se rellena por
 * abajo y por la derecha, así que las cajas salen ya en coordenadas de la imagen. Equivale a
 * lab/eval/plate_cnn_eval.py::detect (decodeCenterNet ≡ lab/anon/centernet.py::decode).
 *
 * Crea Mats: construir solo después de cargar OpenCV. Uso desde un solo hilo (el de PlateWorker).
 */
class PlateDetector(modelPath: String) {

    private val net = Dnn.readNetFromONNX(modelPath)
    private val padded = Mat()
    private val outputs = ArrayList<Mat>()

    /** Matrículas de la imagen RGB `rgb` con puntuación ≥ `threshold`, en sus coordenadas, de más a menos puntuación. */
    fun detect(rgb: Mat, threshold: Float = Config.PLATE_CNN_THRESHOLD): List<Detection> {
        check(rgb.channels() == 3) { "La CNN de matrículas espera RGB" }
        val w = roundUp(rgb.cols())
        val h = roundUp(rgb.rows())
        Core.copyMakeBorder(rgb, padded, 0, h - rgb.rows(), 0, w - rgb.cols(), Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0))
        val blob = Dnn.blobFromImage(padded, 1.0, Size(), Scalar(0.0), false, false, CvType.CV_32F)
        try {
            net.setInput(blob, "image")
            outputs.clear()
            net.forward(outputs, OUTPUT_NAMES)
            check(outputs.size == OUTPUT_NAMES.size) { "La red de matrículas no ha dado sus 3 salidas" }
            val gh = outputs[0].size(2)
            val gw = outputs[0].size(3)
            // Si la salida no tiene la forma esperada, mejor fallar (y no pintar el fotograma) que
            // interpretar mal las cajas y dejar matrículas sin tapar.
            check(gh * Config.PLATE_CNN_STRIDE == h && gw * Config.PLATE_CNN_STRIDE == w) {
                "Salida de la red de matrículas inesperada: ${gw}×$gh para una entrada de ${w}×$h"
            }
            return decodeCenterNet(
                floats(outputs[0], gw * gh), floats(outputs[1], 2 * gw * gh), floats(outputs[2], 2 * gw * gh),
                gw, gh, Config.PLATE_CNN_STRIDE, threshold, Config.PLATE_CNN_MAX_DETECTIONS,
            )
        } finally {
            blob.release()
            for (m in outputs) m.release()
        }
    }

    private fun floats(m: Mat, n: Int): FloatArray {
        check(m.total().toInt() == n && m.type() == CvType.CV_32F) { "Salida de la red de matrículas inesperada: $m" }
        val out = FloatArray(n)
        m.reshape(1, 1).get(0, 0, out)
        return out
    }

    private companion object {
        // Tiene que ser un java.util.ArrayList de verdad: el JNI de OpenCV (List_to_vector_String) llama a
        // ArrayList.size()/get() sobre ella, y con el listOf() de Kotlin (Arrays$ArrayList) Android aborta la app
        // ("JNI DETECTED ERROR … can't call int java.util.ArrayList.size()").
        val OUTPUT_NAMES: ArrayList<String> = arrayListOf("heatmap", "size", "offset")
        const val MULTIPLE = 32

        fun roundUp(v: Int) = (v + MULTIPLE - 1) / MULTIPLE * MULTIPLE
    }
}
