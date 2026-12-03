package dev.outis.detect

import dev.outis.Config
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.dnn.Dnn
import org.opencv.imgproc.Imgproc

/**
 * Vehículos (coche, moto, autobús, camión) con NanoDet-Plus de opencv_zoo, con OpenCV DNN, como YuNet.
 * Equivale a lab/anon/nanodet.py::detect_vehicles; la decodificación (Kotlin puro) está en NanoDet.
 *
 * El fotograma RGBA se reduce a 416 de lado largo, se pasa a BGR, se centra en 416×416 con bandas negras
 * (letterbox) y se normaliza con la media y la desviación de NanoDet.
 *
 * Crea Mats: construir solo después de cargar OpenCV. Uso desde un solo hilo (el de PlateWorker).
 */
class CarDetector(modelPath: String) {

    private val net = Dnn.readNetFromONNX(modelPath)

    // Un java.util.ArrayList de verdad, por el JNI de OpenCV (ver PlateDetector.OUTPUT_NAMES).
    private val outputNames: ArrayList<String> = ArrayList(net.unconnectedOutLayersNames)
    private val resized = Mat()
    private val bgr = Mat()
    private val canvas = Mat()
    private val input = Mat()
    private val outputs = ArrayList<Mat>()
    private val mean = Scalar(NanoDet.MEAN[0], NanoDet.MEAN[1], NanoDet.MEAN[2])
    private val std = Scalar(NanoDet.STD[0], NanoDet.STD[1], NanoDet.STD[2])

    /** Vehículos del fotograma RGBA, en sus coordenadas, de más a menos puntuación (NMS sin distinguir clases). */
    fun detect(rgba: Mat, threshold: Float = Config.CAR_SCORE_THRESHOLD): List<Vehicle> {
        val side = Config.NANODET_SIDE
        val lb = NanoDet.letterbox(rgba.cols(), rgba.rows(), side)
        Imgproc.resize(rgba, resized, Size(lb.width.toDouble(), lb.height.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        Imgproc.cvtColor(resized, bgr, Imgproc.COLOR_RGBA2BGR)
        canvas.create(side, side, CvType.CV_8UC3)
        canvas.setTo(Scalar(0.0, 0.0, 0.0))
        val roi = canvas.submat(lb.top, lb.top + lb.height, lb.left, lb.left + lb.width)
        bgr.copyTo(roi)
        roi.release()
        canvas.convertTo(input, CvType.CV_32F)
        Core.subtract(input, mean, input)
        Core.divide(input, std, input)
        val blob = Dnn.blobFromImage(input)
        try {
            net.setInput(blob)
            outputs.clear()
            net.forward(outputs, outputNames)
            val found = NanoDet.decode(levels(side), side, NanoDet.VEHICLE_CLASSES, threshold)
            val boxes = found.map { NanoDet.unletterbox(it.box, lb, rgba.cols(), rgba.rows()) }
            return nms(boxes, found.map { it.score }, Config.CAR_NMS_IOU)
                .map { Vehicle(boxes[it], found[it].score, found[it].cls) }
        } finally {
            blob.release()
            for (m in outputs) m.release()
        }
    }

    /**
     * Las 6 salidas, por nivel. Se reconocen por su forma (n filas × 80 puntuaciones, o × 32 distancias), no
     * por su orden. Si no cuadran, se lanza una excepción: mejor no pintar el fotograma que buscar mal.
     */
    private fun levels(side: Int): List<NanoDet.Level> {
        val bins = 4 * (NanoDet.REG_MAX + 1)
        val byShape = HashMap<Pair<Int, Int>, Mat>()
        for (m in outputs) {
            val cols = m.size(m.dims() - 1)
            check(m.type() == CvType.CV_32F && cols > 0) { "Salida de NanoDet inesperada: $m" }
            byShape[Pair(m.total().toInt() / cols, cols)] = m
        }
        return NanoDet.STRIDES.map { stride ->
            val n = (side / stride).let { it * it }
            val scores = byShape[Pair(n, NanoDet.NUM_CLASSES)]
            val dists = byShape[Pair(n, bins)]
            checkNotNull(scores) { "NanoDet no ha dado las puntuaciones del paso $stride" }
            checkNotNull(dists) { "NanoDet no ha dado las distancias del paso $stride" }
            NanoDet.Level(stride, floats(scores), floats(dists))
        }
    }

    private fun floats(m: Mat): FloatArray {
        val out = FloatArray(m.total().toInt())
        m.reshape(1, 1).get(0, 0, out)
        return out
    }
}
