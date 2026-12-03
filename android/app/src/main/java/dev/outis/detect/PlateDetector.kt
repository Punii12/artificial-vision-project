package dev.outis.detect

import dev.outis.Config
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.dnn.Dnn

/**
 * La CNN de matrículas y vehículos (CenterNet sobre MobileNetV3-small, entrenada en lab/train/plate_cnn.py con
 * UC3M-LP, negativos de COCO y vehículos etiquetados por NanoDet; exportada a ONNX), con OpenCV DNN, como YuNet.
 *
 * Una pasada sobre el fotograma da matrículas (rejilla de paso 8: "heatmap", "size", "offset") y vehículos (paso
 * 16: "car_heatmap", "car_size", "car_offset"). La red recibe RGB en 0–255 (normaliza ella misma) y pide lados
 * múltiplos de 32: se rellena por abajo y por la derecha, así que las cajas salen ya en coordenadas de la imagen.
 * Equivale a lab/eval/plate_cars_eval.py::find_plates_single (decodeCenterNet ≡ lab/anon/centernet.py::decode).
 *
 * Si el modelo no tiene la cabeza de vehículos (la red v2), el constructor falla: la app arranca sin matrículas
 * y avisa, en vez de buscar mal. Crea Mats: construir solo después de cargar OpenCV. Uso desde un solo hilo.
 */
class PlateDetector(modelPath: String) {

    /** Lo hallado en una imagen: matrículas y vehículos, en sus coordenadas, de más a menos puntuación. */
    class Found(val plates: List<Detection>, val vehicles: List<Vehicle>)

    private val net = Dnn.readNetFromONNX(modelPath)
    private val padded = Mat()
    private val outputs = ArrayList<Mat>()

    init {
        val names = net.unconnectedOutLayersNames
        check(OUTPUT_NAMES.all { it in names }) {
            "El modelo de matrículas no tiene la cabeza de vehículos (¿es la red v2?): salidas $names"
        }
    }

    /** Matrículas con puntuación ≥ `plateThreshold` y vehículos con ≥ `vehicleThreshold` en la imagen RGB `rgb`. */
    fun detect(rgb: Mat, plateThreshold: Float, vehicleThreshold: Float = Config.VEHICLE_HEAD_THRESHOLD): Found {
        check(rgb.channels() == 3) { "La CNN de matrículas espera RGB" }
        val w = roundUp(rgb.cols())
        val h = roundUp(rgb.rows())
        Core.copyMakeBorder(rgb, padded, 0, h - rgb.rows(), 0, w - rgb.cols(), Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0))
        val blob = Dnn.blobFromImage(padded, 1.0, Size(), Scalar(0.0), false, false, CvType.CV_32F)
        try {
            net.setInput(blob, "image")
            outputs.clear()
            net.forward(outputs, OUTPUT_NAMES)
            check(outputs.size == OUTPUT_NAMES.size) { "La red de matrículas no ha dado sus ${OUTPUT_NAMES.size} salidas" }
            val plates = decode(0, w, h, Config.PLATE_CNN_STRIDE, plateThreshold, Config.PLATE_CNN_MAX_DETECTIONS)
            val vehicles = decode(3, w, h, Config.VEHICLE_CNN_STRIDE, vehicleThreshold, Config.VEHICLE_MAX_DETECTIONS)
                .map { Vehicle(it.box, it.score) }
            return Found(plates, vehicles)
        } finally {
            blob.release()
            for (m in outputs) m.release()
        }
    }

    /** Solo matrículas (para el recorte de un vehículo): las salidas de vehículos no se piden. */
    fun detectPlates(rgb: Mat, threshold: Float): List<Detection> {
        check(rgb.channels() == 3) { "La CNN de matrículas espera RGB" }
        val w = roundUp(rgb.cols())
        val h = roundUp(rgb.rows())
        Core.copyMakeBorder(rgb, padded, 0, h - rgb.rows(), 0, w - rgb.cols(), Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0))
        val blob = Dnn.blobFromImage(padded, 1.0, Size(), Scalar(0.0), false, false, CvType.CV_32F)
        try {
            net.setInput(blob, "image")
            outputs.clear()
            net.forward(outputs, PLATE_OUTPUT_NAMES)
            check(outputs.size == PLATE_OUTPUT_NAMES.size) { "La red de matrículas no ha dado sus 3 salidas" }
            return decode(0, w, h, Config.PLATE_CNN_STRIDE, threshold, Config.PLATE_CNN_MAX_DETECTIONS)
        } finally {
            blob.release()
            for (m in outputs) m.release()
        }
    }

    /** Decodifica las salidas `first`…`first`+2 (heatmap, size, offset) de una rejilla de paso `stride`. */
    private fun decode(first: Int, w: Int, h: Int, stride: Int, threshold: Float, max: Int): List<Detection> {
        val gh = outputs[first].size(2)
        val gw = outputs[first].size(3)
        // Si la salida no tiene la forma esperada, mejor fallar (y no pintar el fotograma) que interpretar mal
        // las cajas y dejar matrículas sin tapar.
        check(gh * stride == h && gw * stride == w) {
            "Salida ${OUTPUT_NAMES[first]} inesperada: ${gw}×$gh para una entrada de ${w}×$h con paso $stride"
        }
        val n = gw * gh
        return decodeCenterNet(
            floats(outputs[first], n), floats(outputs[first + 1], 2 * n), floats(outputs[first + 2], 2 * n),
            gw, gh, stride, threshold, max,
        )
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
        val OUTPUT_NAMES: ArrayList<String> =
            arrayListOf("heatmap", "size", "offset", "car_heatmap", "car_size", "car_offset")
        val PLATE_OUTPUT_NAMES: ArrayList<String> = arrayListOf("heatmap", "size", "offset")
        const val MULTIPLE = 32

        fun roundUp(v: Int) = (v + MULTIPLE - 1) / MULTIPLE * MULTIPLE
    }
}
