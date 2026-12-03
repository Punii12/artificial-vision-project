package dev.outis

import dev.outis.anonymize.Pixelator
import dev.outis.detect.FaceDetector
import dev.outis.detect.PlateDetector
import dev.outis.geom.Geometry
import dev.outis.render.FrameStats
import dev.outis.render.Stage
import dev.outis.track.CameraMotion
import dev.outis.track.NccRelocalizer
import dev.outis.track.Tracker
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * El pipeline de Outis: un fotograma RGBA entra y sale anonimizado (en sitio).
 *
 * Si `process` lanza una excepción, ese fotograma NO debe mostrarse ni grabarse (principio 3).
 * Uso desde un solo hilo (el de análisis); `detector` y `detectLongSide` se pueden cambiar desde la interfaz
 * y se aplican en el siguiente fotograma.
 *
 * `plateDetector`: la CNN de matrículas, o null si su modelo no está en assets/models/ (entonces solo caras).
 */
class Pipeline(detector: FaceDetector, private val plateDetector: PlateDetector?) {

    /** YuNet o el modo clásico (HaarFaceDetector). */
    @Volatile
    var detector: FaceDetector = detector

    @Volatile
    var detectLongSide: Int = Config.DETECT_LONG_SIDE

    /** Trabaja en coordenadas del fotograma completo: cambiar `detectLongSide` no afecta a los tracks. */
    val tracker = Tracker()

    /** Tracker v2: relocalización por NCC de las caras que YuNet pierde. Apagado por defecto (v1); se enciende desde "Depuración". */
    @Volatile
    var useNcc: Boolean = Config.TRACK_USE_NCC

    /** Tracker v3: compensa el movimiento de la cámara (ORB + RANSAC). Apagado por defecto; se enciende desde "Depuración". */
    @Volatile
    var useCameraMotion: Boolean = Config.TRACK_USE_CAMERA_MOTION

    /** Matrículas (CLAUDE.md §5.3). Se pueden apagar desde "Depuración". */
    @Volatile
    var usePlates: Boolean = plateDetector != null

    /**
     * Tracker de matrículas, aparte del de caras. Como se detectan cada PLATE_DETECT_EVERY fotogramas, entre medias
     * las mantiene tapadas (perdidas, a velocidad constante); aguanta PLATE_TRACK_MAX_AGE sin detección.
     * Las matrículas nunca se destapan (no hay VISIBLE para ellas).
     */
    val plateTracker = Tracker(maxAge = Config.PLATE_TRACK_MAX_AGE, anonMargin = Config.PLATE_ANON_MARGIN)

    private var frameIndex = 0L
    private val ncc = NccRelocalizer()
    private val cameraMotion = CameraMotion()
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
        //    Con NCC (v2), los tracks que YuNet no encuentra se buscan por su plantilla. Va ANTES de pixelar:
        //    las plantillas y la búsqueda necesitan la cara, no la máscara. Las plantillas solo viven en
        //    memoria, mientras existe su track.
        val sx = frameW.toFloat() / det.width
        val sy = frameH.toFloat() / det.height
        val boxes = detections.map { it.box.scaled(sx, sy) }

        // 3a. v3: cómo se ha movido la cámara desde el fotograma anterior, con puntos del fondo (las caras
        //     detectadas y las que sigue el tracker quedan fuera).
        val motion = if (useCameraMotion) {
            cameraMotion.estimate(rgba, boxes + tracker.tracks.map { it.box })
        } else {
            cameraMotion.reset()
            null
        }
        t = stats.mark(Stage.MOTION, t)

        // 3b. El tracker, con la NCC (v2) y el movimiento de la cámara (v3) si están encendidos.
        val cover = if (useNcc) {
            ncc.prepare(rgba)
            tracker.update(boxes, motion, ncc).also { ncc.updateTemplates(tracker.tracks) }
        } else {
            ncc.clear()
            tracker.update(boxes, motion)
        }
        t = stats.mark(Stage.TRACK, t)

        // 3c. Matrículas: la CNN cada PLATE_DETECT_EVERY fotogramas (CLAUDE.md §5.3); entre medias, su tracker las
        //     mantiene tapadas. Va antes de pixelar las caras: la red ve el fotograma sin tocar.
        val detectPlates = usePlates && frameIndex % Config.PLATE_DETECT_EVERY == 0L
        val plates = if (detectPlates) plateDetector?.detect(rgba)?.map { it.box }.orEmpty() else emptyList()
        val plateCover = plateTracker.update(plates)
        frameIndex++
        t = stats.mark(Stage.PLATES, t)

        // 4. Se tapa lo que dicen los trackers: las detecciones de este fotograma ∪ los tracks perdidos
        //    que siguen vivos, con el margen ya aplicado (ARCHITECTURE §2).
        for (box in cover + plateCover) {
            val rect = box.toPixelRect(frameW, frameH)
            if (rect != null) pixelator.pixelate(rgba, rect)
        }
        stats.mark(Stage.PIXELATE, t)

        stats.faces = detections.size
        stats.tracks = tracker.tracks.size
        stats.lostTracks = tracker.tracks.count { it.isLost }
        stats.nccTracks = tracker.tracks.count { it.isRelocalized }
        stats.motionInliers = if (useCameraMotion) cameraMotion.lastInliers else -1
        stats.plates = if (usePlates && plateDetector != null) plateTracker.tracks.size else -1
        stats.detectSize = det
    }
}
