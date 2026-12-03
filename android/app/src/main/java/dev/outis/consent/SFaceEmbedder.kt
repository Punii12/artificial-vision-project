package dev.outis.consent

import dev.outis.detect.Detection
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.objdetect.FaceRecognizerSF

/**
 * La firma de una cara con SFace (opencv_zoo, Apache 2.0), con OpenCV como YuNet: la cara se alinea con sus 5
 * puntos de YuNet (alignCrop, 112×112) y la red da 128 números. Dos firmas de la misma persona se parecen
 * (coseno alto); de la firma no se puede reconstruir la cara.
 *
 * Solo para caras de YuNet: el modo clásico (Haar) no da los puntos, así que con él no se reconoce a nadie.
 * Crea Mats: construir solo después de cargar OpenCV. Uso desde un solo hilo (el de análisis).
 */
class SFaceEmbedder(modelPath: String) {

    private val recognizer = FaceRecognizerSF.create(modelPath, "")
    private val row = Mat(1, 15, CvType.CV_32F)
    private val aligned = Mat()
    private val feature = Mat()

    /** Firma de la cara `det`, detectada por YuNet en `bgr` (en sus coordenadas), o null si no tiene puntos. */
    fun embed(bgr: Mat, det: Detection): FloatArray? {
        val landmarks = det.landmarks ?: return null
        if (landmarks.size < 10) return null
        // La fila de YuNet: caja (x, y, w, h), 5 puntos (x, y) y puntuación.
        val v = FloatArray(15)
        v[0] = det.box.x
        v[1] = det.box.y
        v[2] = det.box.w
        v[3] = det.box.h
        for (i in 0 until 10) v[4 + i] = landmarks[i]
        v[14] = det.score
        row.put(0, 0, v)
        recognizer.alignCrop(bgr, row, aligned)
        recognizer.feature(aligned, feature)
        check(feature.total() > 0 && feature.type() == CvType.CV_32F) { "SFace no ha dado una firma: $feature" }
        val out = FloatArray(feature.total().toInt())
        feature.reshape(1, 1).get(0, 0, out)
        return out
    }
}
