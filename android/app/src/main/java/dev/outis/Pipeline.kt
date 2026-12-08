package dev.outis

import dev.outis.anonymize.Pixelator
import dev.outis.consent.Consent
import dev.outis.consent.ConsentGeometry
import dev.outis.consent.ConsentWorker
import dev.outis.consent.Enrollment
import dev.outis.consent.FaceConsent
import dev.outis.consent.FaceView
import dev.outis.consent.Hand
import dev.outis.consent.Palm
import dev.outis.consent.SessionGallery
import dev.outis.consent.WhitelistStore
import dev.outis.detect.Detection
import dev.outis.detect.scaled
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
 * `consentWorker` (SFace y MediaPipe, en su hilo) y `whitelist`: el consentimiento (H6, H7). Sin SFace no se
 * reconoce a nadie ni se puede dar de alta; sin MediaPipe no hay gesto. Sin ninguno, se tapa todo.
 */
class Pipeline(
    detector: FaceDetector,
    private val plateWorker: PlateWorker?,
    private val consentWorker: ConsentWorker? = null,
    val whitelist: WhitelistStore? = null,
) : Closeable {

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

    /**
     * Consentimiento (CLAUDE.md §5.4): una cara solo se destapa con el gesto o si se la reconoce en la lista
     * blanca. Se apaga desde "Depuración" (entonces se tapa todo).
     */
    @Volatile
    var useConsent: Boolean = Config.CONSENT_ENABLED && consentWorker != null &&
        (consentWorker.canRecognize || consentWorker.canGesture)

    /** Estados ANON/VISIBLE de las caras. */
    val consent = FaceConsent()

    /** Con SFace se puede reconocer y dar de alta; sin él, no hay lista blanca. */
    val canRecognize: Boolean get() = consentWorker?.canRecognize == true

    /** Dónde corre MediaPipe ("GPU"/"CPU"), para el overlay. */
    val palmsOn: String? get() = consentWorker?.palmsOn

    /** Fotograma en que se pidió la última búsqueda de manos. */
    private var lastPalmJob = Long.MIN_VALUE / 2

    /** Ancho (px del fotograma) de la cara del alta cuya firma se ha pedido al hilo. */
    private var pendingEnrollWidth = 0f

    /** El fotograma reducido para MediaPipe (si GESTURE_LONG_SIDE es menor que el fotograma). */
    private val gestureSmall = Mat()

    /**
     * Las manos de la última búsqueda de MediaPipe, con su gesto y su puntuación, en coordenadas del fotograma en
     * que se buscaron. Solo para "Depuración": ver qué ve MediaPipe cuando el gesto no cuenta.
     */
    var lastHands: List<Hand> = emptyList()
        private set

    /** El fotograma entero en BGR, para SFace, si la detección va a menos resolución. */
    private val fullBgr = Mat()

    /** Alta en curso en la lista blanca (la crea la interfaz, con el consentimiento ya dado), o null. */
    @Volatile
    var enrollment: Enrollment? = null

    /** Se llama (en el hilo de análisis) con cada paso del alta. */
    @Volatile
    var onEnrollment: ((Enrollment, Enrollment.Status) -> Unit)? = null

    /** Fotograma clave en que se reconoció por última vez cada track: se reconocen por turnos. */
    private val lastRecognized = HashMap<Int, Long>()

    /**
     * Quien ha dado el consentimiento con el gesto, recordado solo en memoria (CLAUDE.md §5.4): si vuelve, se le
     * reconoce sin repetirlo. Solo la toca el hilo de análisis; se pierde al cerrar la app o con `forgetGestures`.
     */
    private val gallery = SessionGallery()

    /** Cuántas personas recuerda la galería del gesto (para la interfaz). */
    @Volatile
    var galleryPeople = 0
        private set

    @Volatile
    private var forgetRequested = false

    /**
     * Desde la interfaz: olvida a todos los de la galería del gesto, y quien esté destapado por el gesto vuelve a
     * taparse (en el siguiente fotograma).
     */
    fun forgetGestures() {
        forgetRequested = true
    }

    /** El nombre de una persona reconocida: de la lista blanca, o null si es alguien recordado por el gesto. */
    fun personName(personId: Int): String? =
        if (SessionGallery.isSessionId(personId)) null else whitelist?.current?.name(personId)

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

        // 3d. Consentimiento (H6, H7): qué caras se destapan. Antes de pixelar: SFace y MediaPipe necesitan la cara
        //     y la mano sin tapar. Ni las firmas ni las imágenes salen de aquí (salvo un alta terminada).
        val cw = consentWorker
        val visible = if (cw != null && (useConsent || enrollment != null)) {
            consentStep(cw, rgba, keyframe, detections, sx, sy, flowOn, stats)
        } else {
            consent.clear()
            lastRecognized.clear()
            emptySet()
        }
        val faceCover = if (visible.isEmpty()) cover else tracker.cover(visible)
        t = stats.mark(Stage.CONSENT, t)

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
        for (box in faceCover + plateCover) {
            val rect = box.toPixelRect(frameW, frameH)
            if (rect != null) pixelator.pixelate(rgba, rect)
        }
        stats.mark(Stage.PIXELATE, t)

        stats.faces = lastDetectedFaces
        stats.faceFlow = flowOn
        stats.keyframe = keyframe
        stats.visibleFaces = visible.size
        stats.palmsOn = palmsOn
        stats.tracks = tracker.tracks.size
        stats.lostTracks = tracker.tracks.count { it.isLost }
        stats.nccTracks = tracker.tracks.count { it.isRelocalized }
        stats.motionInliers = if (useCameraMotion) cameraMotion.lastInliers else -1
        stats.plates = if (platesOn) plateTracker.tracks.size else -1
        stats.detectSize = det
    }

    /**
     * Un fotograma de consentimiento (ARCHITECTURE §3.8). El trabajo pesado (SFace, MediaPipe) va en ConsentWorker;
     * aquí solo se recoge lo que haya terminado, se le da trabajo nuevo si está libre y se decide quién se destapa.
     * `detections` son las de este fotograma (vacías si no es clave), en coordenadas de `bgr`; `sx` y `sy`, su
     * escala al fotograma. SFace trabaja sobre el fotograma entero, no sobre la imagen de detección: a 320 o 480 px
     * de detección, la cara tendría menos píxeles. El alta funciona aunque `useConsent` esté apagado. Devuelve los
     * tracks que se destapan.
     */
    private fun consentStep(
        worker: ConsentWorker,
        rgba: Mat,
        keyframe: Boolean,
        detections: List<Detection>,
        sx: Float,
        sy: Float,
        flowOn: Boolean,
        stats: FrameStats,
    ): Set<Int> {
        val now = System.nanoTime() / 1_000_000
        val consentOn = useConsent
        val ids = tracker.detectionTrackIds
        val list = whitelist?.current
        val alive = tracker.tracks.mapTo(HashSet()) { it.id }
        lastRecognized.keys.retainAll(alive)   // solo tracks vivos: no crece
        gallery.retainTracks(alive)
        if (forgetRequested) {
            forgetRequested = false
            gallery.clear()
            consent.clear()                    // quien estaba destapado por el gesto, se tapa
        }

        // 1. Lo que haya terminado el hilo: firmas (se comparan aquí con la lista blanca actual, así un borrado
        //    cuenta enseguida, y con la galería del gesto), palmas y la firma del alta. La firma de una cara
        //    destapada por el gesto se guarda en la galería, para reconocerla si vuelve.
        val recognized = HashMap<Int, Int?>()
        var palms: List<Palm>? = null
        val e = enrollment?.takeIf { !it.finished }
        worker.poll()?.let { res ->
            stats.consentMs = res.ms
            for ((id, emb) in res.embeddings) {
                if (id !in alive) continue
                if (consent.consent(id) == Consent.Gesture) gallery.add(id, emb, now)
                recognized[id] = listOfNotNull(list?.best(emb), gallery.best(emb)).maxByOrNull { it.similarity }?.personId
            }
            res.hands?.let { hands ->
                lastHands = hands
                palms = hands.filter { it.isOpenPalm }.map { it.center }
            }
            val emb = res.enrollEmbedding
            if (e != null && emb != null) onEnrollment?.invoke(e, e.offer(now, 1, pendingEnrollWidth, true, emb))
        }

        // 2. Alta en curso, en los fotogramas clave: con UNA cara, de frente y cerca, se pide su firma al hilo;
        //    si no, se dice por qué se espera.
        var enrollDetection: Detection? = null
        if (keyframe && e != null && !e.finished) {
            val single = detections.singleOrNull()
            val width = (single?.box?.w ?: 0f) * sx
            val frontal = ConsentGeometry.isFrontal(single?.landmarks)
            if (single != null && frontal && width >= Config.ENROLL_MIN_FACE_PX && worker.canRecognize) {
                enrollDetection = single
                pendingEnrollWidth = width
            } else {
                onEnrollment?.invoke(e, e.offer(now, detections.size, width, frontal, null))
            }
        }

        // 3. Trabajo nuevo, si el hilo está libre:
        //    - SFace, en los fotogramas clave: hasta RECOGNIZE_PER_KEYFRAME caras, por turnos. Primero las
        //      destapadas por la lista blanca o la galería, que hay que confirmar; luego las destapadas por el
        //      gesto a las que les faltan firmas en la galería (de frente); luego las que hace más que no se miran.
        //      Las destapadas por el gesto que ya tienen sus firmas no se miran: no hace falta;
        //    - manos, como mucho cada GESTURE_EVERY fotogramas y solo si hay caras.
        if (worker.isIdle) {
            val canMatch = (list != null && !list.isEmpty) || !gallery.isEmpty
            val faces = if (consentOn && keyframe && worker.canRecognize) {
                detections.indices.mapNotNull { i ->
                    val det = detections[i]
                    val id = ids[i]
                    val priority = when (consent.consent(id)) {
                        is Consent.Whitelisted -> 0
                        Consent.Gesture -> if (gallery.wants(id, now) && ConsentGeometry.isFrontal(det.landmarks)) 1 else null
                        null -> if (canMatch) 2 else null
                    }
                    if (det.landmarks == null || priority == null) null else Triple(i, id, priority)
                }
                    .sortedWith(compareBy({ it.third }, { lastRecognized[it.second] ?: Long.MIN_VALUE }))
                    .take(Config.RECOGNIZE_PER_KEYFRAME)
                    .map { (i, id, _) -> ConsentWorker.Face(id, detections[i].scaled(sx, sy)) }
            } else {
                emptyList()
            }
            val wantPalms = consentOn && worker.canGesture && tracker.tracks.isNotEmpty() &&
                frameIndex - lastPalmJob >= Config.GESTURE_EVERY
            val palmsImage = when {
                !wantPalms -> null
                else -> {
                    val s = Geometry.detectionSize(rgba.cols(), rgba.rows(), Config.GESTURE_LONG_SIDE)
                    if (s.width == rgba.cols() && s.height == rgba.rows()) {
                        rgba                      // el hilo lo copia antes de que se pixele nada
                    } else {
                        Imgproc.resize(rgba, gestureSmall, Size(s.width.toDouble(), s.height.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                        gestureSmall
                    }
                }
            }
            // SFace, sobre el fotograma entero en BGR (si la detección va a 640, ya es `bgr`).
            val frameBgr = when {
                faces.isEmpty() && enrollDetection == null -> null
                bgr.cols() == rgba.cols() && bgr.rows() == rgba.rows() -> bgr
                else -> fullBgr.also { Imgproc.cvtColor(rgba, it, Imgproc.COLOR_RGBA2BGR) }
            }
            val taken = worker.offer(
                frameIndex, frameBgr, faces, enrollDetection?.scaled(sx, sy),
                palmsImage, rgba.cols(), rgba.rows(),
            )
            if (taken) {
                if (wantPalms) lastPalmJob = frameIndex
                for (f in faces) lastRecognized[f.trackId] = frameIndex
            }
        }

        if (!consentOn) {
            consent.clear()
            lastHands = emptyList()
            return emptySet()
        }

        // 4. Quién se destapa.
        val frontal = HashMap<Int, Boolean>()
        for ((d, det) in detections.withIndex()) if (det.landmarks != null) frontal[ids[d]] = ConsentGeometry.isFrontal(det.landmarks)
        val faces = tracker.tracks.map { tr ->
            // Confirmado: detectado en el último fotograma clave y seguido sin perderse desde entonces.
            val confirmed = tr.sinceMeasured == 0 && if (flowOn) tr.misses < Config.FACE_DETECT_EVERY else tr.misses == 0
            // Seguido: encontrado en este fotograma, aunque sea solo por el flujo (YuNet no siempre ve la cara con la
            // mano al lado). Basta para que cuente la palma, no para destaparla. Con la NCC, no: se iba a otras cosas.
            val tracked = tr.sinceMeasured == 0 && (flowOn || tr.misses == 0)
            FaceView(tr.id, tr.box, confirmed, frontal[tr.id], tracked)
        }
        val visible = consent.update(now, faces, palms, recognized) { gallery.contains(it) || list?.contains(it) == true }
        galleryPeople = gallery.size
        return visible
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
        consentWorker?.close()
    }
}
