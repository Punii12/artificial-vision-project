package dev.outis

import dev.outis.anonymize.Pixelator
import dev.outis.detect.FaceDetector
import dev.outis.detect.PlateWorker
import dev.outis.detect.Vehicle
import dev.outis.geom.Box
import dev.outis.geom.Geometry
import dev.outis.render.FrameStats
import dev.outis.render.Stage
import dev.outis.track.CameraMotion
import dev.outis.track.LkFlow
import dev.outis.track.NccRelocalizer
import dev.outis.track.PlateTracker
import dev.outis.track.Tracker
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.Closeable

/**
 * El pipeline de Outis: un fotograma RGBA entra y sale anonimizado (en sitio).
 *
 * Si `process` lanza una excepción, ese fotograma NO debe mostrarse ni grabarse (principio 3).
 * Uso desde un solo hilo (el de análisis); `detector` y `detectLongSide` se pueden cambiar desde la interfaz
 * y se aplican en el siguiente fotograma.
 *
 * `plateWorker`: la búsqueda de matrículas en su hilo, o null si el modelo de la CNN no está en assets/models/
 * (entonces solo caras). Cerrar el Pipeline la detiene.
 */
class Pipeline(detector: FaceDetector, private val plateWorker: PlateWorker?) : Closeable {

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
    var usePlates: Boolean = plateWorker != null

    /**
     * Matrículas que se están tapando (ARCHITECTURE §3.7): las búsquedas llegan de otro hilo, con
     * PLATE_SEARCH_REST fotogramas de descanso entre una y otra, y entre medias cada caja se mueve con el flujo
     * óptico. Nunca se destapan.
     */
    val plateTracker = PlateTracker()

    /** Vehículos de la última búsqueda, en coordenadas del fotograma en que se buscaron. Para el overlay. */
    var lastCars: List<Vehicle> = emptyList()
        private set

    private var frameIndex = 0L
    private val lk = LkFlow()
    private val gray = Mat()
    private val prevGray = Mat()

    /** El gris del fotograma que está buscando (o acaba de buscar) PlateWorker. */
    private val searchedGray = Mat()

    /** Resultados de búsquedas empezadas antes de este fotograma se descartan (se apagaron las matrículas). */
    private var platesSince = 0L

    /** Fotograma en que se recogió (o falló) la última búsqueda. */
    private var lastSearchDone = Long.MIN_VALUE / 2
    private var platesFailure: Exception? = null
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

        // 3c. Matrículas: el flujo óptico mueve las máscaras en cada fotograma, y las búsquedas (en otro hilo)
        //     las crean y las corrigen. Va antes de pixelar las caras: la búsqueda recibe el fotograma sin tocar.
        val worker = plateWorker
        val plateCover = if (usePlates && worker != null) trackPlates(worker, rgba, stats) else {
            resetPlates()
            emptyList()
        }
        frameIndex++
        t = stats.mark(Stage.PLATES, t)
        // Fail-closed: si la búsqueda de matrículas falla, no se pinta el fotograma (principio 3).
        platesFailure?.let { throw IllegalStateException("La búsqueda de matrículas ha fallado", it) }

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
        stats.plates = if (usePlates && worker != null) plateTracker.tracks.size else -1
        stats.detectSize = det
    }

    /** Un fotograma de matrículas (ARCHITECTURE §3.7). Devuelve lo que hay que tapar. */
    private fun trackPlates(worker: PlateWorker, rgba: Mat, stats: FrameStats): List<Box> {
        Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
        // 1. Cada máscara se mueve con el flujo desde el fotograma anterior. En el primero, o si ha cambiado el
        //    tamaño (se ha girado el móvil o cambiado de cámara), se empieza de cero.
        if (!prevGray.empty() && prevGray.size() == gray.size()) {
            plateTracker.step(lk.between(prevGray, gray), lk.corners(gray))
        } else {
            plateTracker.clear()
        }
        // 2. Si ha acabado una búsqueda, lo hallado se trae (con el flujo) desde su fotograma hasta este.
        val result = try {
            worker.poll()
        } catch (e: Exception) {
            platesFailure = e
            lastSearchDone = frameIndex
            null
        }
        if (result != null) lastSearchDone = frameIndex
        if (result != null && result.frameIndex >= platesSince) {
            platesFailure = null
            stats.plateSearchMs = result.ms
            stats.cars = result.found.cars.size
            lastCars = result.found.cars
            if (searchedGray.size() == gray.size()) {
                plateTracker.detected(result.found.hits, lk.between(searchedGray, gray), lk.corners(searchedGray), lk.corners(gray))
            }
        }
        // 3. Si el hilo está libre y ya ha descansado PLATE_SEARCH_REST fotogramas, busca en este fotograma,
        //    copiado antes de pixelar nada.
        if (frameIndex - lastSearchDone >= Config.PLATE_SEARCH_REST && worker.offer(rgba, frameIndex)) {
            gray.copyTo(searchedGray)
        }
        gray.copyTo(prevGray)
        return plateTracker.covers()
    }

    private fun resetPlates() {
        plateTracker.clear()
        prevGray.release()
        lastCars = emptyList()
        platesFailure = null
        platesSince = frameIndex + 1
    }

    override fun close() {
        plateWorker?.close()
    }
}
