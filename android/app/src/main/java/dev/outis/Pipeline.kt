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
import dev.outis.track.FaceFlow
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
 * Uso desde un solo hilo (el de análisis); `detector`, `detectLongSide` y los modos se pueden cambiar desde la
 * interfaz y se aplican en el siguiente fotograma.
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

    /**
     * Caras con flujo óptico: el detector solo cada FACE_DETECT_EVERY fotogramas, y entre medias cada cara se
     * mueve con Lucas-Kanade (FaceFlow). Encendido por defecto; se apaga desde "Depuración" (detector en cada
     * fotograma, como antes). Con él encendido, la NCC no se usa.
     */
    @Volatile
    var useFaceFlow: Boolean = Config.FACE_USE_FLOW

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

    /** El fotograma en gris (para el flujo óptico de caras y matrículas) y el del fotograma anterior. */
    private val gray = Mat()
    private val prevGray = Mat()
    private var hasPrevGray = false

    private val faceFlow = FaceFlow()

    /** El flujo de alguna cara falló en el fotograma anterior: el detector se ejecuta en este sin esperar. */
    private var forceDetect = true
    private var lastDetectedFaces = 0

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
        val flowOn = useFaceFlow
        val worker = plateWorker
        val platesOn = usePlates && worker != null

        // 0. El gris, una vez para caras y matrículas. Hay flujo si hay fotograma anterior del mismo tamaño
        //    (girar el móvil o cambiar de cámara lo cambia).
        var t = System.nanoTime()
        val needGray = flowOn || platesOn
        if (needGray) Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
        val flowReady = needGray && hasPrevGray && prevGray.size() == gray.size()

        // 1. ¿Fotograma clave? Sin flujo de caras, todos. Con él, 1 de cada FACE_DETECT_EVERY, y también si el
        //    flujo de alguna cara falló en el anterior o no hay fotograma anterior (fail-closed).
        val keyframe = !flowOn || forceDetect || !flowReady || frameIndex % Config.FACE_DETECT_EVERY == 0L

        // 2. Imagen para el detector (reducida si hace falta, en BGR) y detección, solo en los fotogramas clave.
        if (keyframe) {
            if (det.width == frameW && det.height == frameH) {
                Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
            } else {
                Imgproc.resize(rgba, small, Size(det.width.toDouble(), det.height.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                Imgproc.cvtColor(small, bgr, Imgproc.COLOR_RGBA2BGR)
            }
        }
        t = stats.mark(Stage.PREPARE, t)
        val detections = if (keyframe) detector.detect(bgr) else emptyList()
        if (keyframe) lastDetectedFaces = detections.size
        t = stats.mark(Stage.DETECT, t)

        // 3. Tracker. La única transformación entre la detección y el fotograma es el cambio de escala.
        //    El flujo y la NCC van ANTES de pixelar: necesitan la cara, no la máscara. Sus puntos y plantillas
        //    solo viven en memoria, mientras existe su track.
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

        // 3b. El tracker: con flujo óptico (por defecto), con NCC (v2) o solo (v1); y con el movimiento de la
        //     cámara (v3) si está encendido.
        val cover = when {
            flowOn -> {
                ncc.clear()
                faceFlow.begin(if (flowReady) lk.between(prevGray, gray) else null)
                tracker.update(boxes, motion, Config.FACE_FLOW_MAX_MISSES, faceFlow).also {
                    faceFlow.end(tracker.tracks, lk.corners(gray))
                    forceDetect = faceFlow.failed
                }
            }
            useNcc -> {
                faceFlow.clear()
                forceDetect = true      // al volver al flujo, las caras aún no tienen puntos
                ncc.prepare(rgba)
                tracker.update(boxes, motion, relocalizer = ncc).also { ncc.updateTemplates(tracker.tracks) }
            }
            else -> {
                faceFlow.clear()
                forceDetect = true
                ncc.clear()
                tracker.update(boxes, motion)
            }
        }
        t = stats.mark(Stage.TRACK, t)

        // 3c. Matrículas: el flujo óptico mueve las máscaras en cada fotograma, y las búsquedas (en otro hilo)
        //     las crean y las corrigen. Va antes de pixelar las caras: la búsqueda recibe el fotograma sin tocar.
        val plateCover = if (platesOn && worker != null) trackPlates(worker, rgba, flowReady, stats) else {
            resetPlates()
            emptyList()
        }
        frameIndex++
        if (needGray) gray.copyTo(prevGray)
        hasPrevGray = needGray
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

        stats.faces = lastDetectedFaces
        stats.faceFlow = flowOn
        stats.keyframe = keyframe
        stats.tracks = tracker.tracks.size
        stats.lostTracks = tracker.tracks.count { it.isLost }
        stats.nccTracks = tracker.tracks.count { it.isRelocalized }
        stats.motionInliers = if (useCameraMotion) cameraMotion.lastInliers else -1
        stats.plates = if (platesOn) plateTracker.tracks.size else -1
        stats.detectSize = det
    }

    /** Un fotograma de matrículas (ARCHITECTURE §3.7), con `gray` ya calculado. Devuelve lo que hay que tapar. */
    private fun trackPlates(worker: PlateWorker, rgba: Mat, flowReady: Boolean, stats: FrameStats): List<Box> {
        // 1. Cada máscara se mueve con el flujo desde el fotograma anterior. En el primero, o si ha cambiado el
        //    tamaño (se ha girado el móvil o cambiado de cámara), se empieza de cero.
        if (flowReady) plateTracker.step(lk.between(prevGray, gray), lk.corners(gray)) else plateTracker.clear()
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
        return plateTracker.covers()
    }

    private fun resetPlates() {
        plateTracker.clear()
        lastCars = emptyList()
        platesFailure = null
        platesSince = frameIndex + 1
    }

    override fun close() {
        plateWorker?.close()
    }
}
