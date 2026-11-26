package dev.outis

import dev.outis.anonymize.Pixelator
import dev.outis.detect.FaceDetector
import dev.outis.geom.Geometry
import dev.outis.render.FrameStats
import dev.outis.render.Stage
import dev.outis.track.Tracker
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * El pipeline de Outis: un fotograma RGBA entra y sale anonimizado (en sitio).
 *
 * Si `process` lanza una excepción, ese fotograma NO debe mostrarse ni grabarse (principio 3).
 * Uso desde un solo hilo (el de análisis); `detectLongSide` se puede cambiar desde la interfaz.
 */
class Pipeline(private val detector: FaceDetector) {

    @Volatile
    var detectLongSide: Int = Config.DETECT_LONG_SIDE

    /** Trabaja en coordenadas del fotograma completo: cambiar `detectLongSide` no afecta a los tracks. */
    val tracker = Tracker()

    private val pixelator = Pixelator()
    private val small = Mat()
    private val bgr = Mat()

    fun process(rgba: Mat, stats: FrameStats) {
        val frameW = rgba.cols()
        val frameH = rgba.rows()
        val det = Geometry.detectionSize(frameW, frameH, detectLongSide)

        // 1. Imagen para el detector: reducida (si hace falta) y en BGR, que es lo que espera YuNet.
        var t = System.nanoTime()
        if (det.width == frameW && det.height == frameH) {
            Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
        } else {
            Imgproc.resize(rgba, small, Size(det.width.toDouble(), det.height.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.cvtColor(small, bgr, Imgproc.COLOR_RGBA2BGR)
        }
        t = stats.mark(Stage.PREPARE, t)

        // 2. Detección en CADA fotograma (saltarse fotogramas dejaría caras sin tapar).
        val detections = detector.detect(bgr)
        t = stats.mark(Stage.DETECT, t)

        // 3. Tracker. La única transformación entre la detección y el fotograma es el cambio de escala.
        val sx = frameW.toFloat() / det.width
        val sy = frameH.toFloat() / det.height
        val cover = tracker.update(detections.map { it.box.scaled(sx, sy) })
        t = stats.mark(Stage.TRACK, t)

        // 4. Se tapa lo que dice el tracker: las detecciones de este fotograma ∪ los tracks perdidos
        //    que siguen vivos, con el margen ya aplicado (ARCHITECTURE §2).
        for (box in cover) {
            val rect = box.toPixelRect(frameW, frameH)
            if (rect != null) pixelator.pixelate(rgba, rect)
        }
        stats.mark(Stage.PIXELATE, t)

        stats.faces = detections.size
        stats.tracks = tracker.tracks.size
        stats.lostTracks = tracker.tracks.count { it.isLost }
        stats.detectSize = det
    }
}
