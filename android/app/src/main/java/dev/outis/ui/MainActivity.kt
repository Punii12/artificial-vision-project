package dev.outis.ui

import android.Manifest
import android.app.AlertDialog
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.OrientationEventListener
import android.widget.EditText
import android.widget.SeekBar
import android.widget.Toast
import androidx.annotation.StringRes
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.ImageProxy
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.isVisible
import dev.outis.Assets
import dev.outis.Config
import dev.outis.Pipeline
import dev.outis.R
import dev.outis.camera.CameraController
import dev.outis.camera.DeviceRotation
import dev.outis.camera.FrameConverter
import dev.outis.databinding.ActivityMainBinding
import dev.outis.detect.HaarFaceDetector
import dev.outis.detect.PlateDetector
import dev.outis.detect.PlateFinder
import dev.outis.consent.Consent
import dev.outis.consent.ConsentWorker
import dev.outis.consent.Enrollment
import dev.outis.consent.SFaceEmbedder
import dev.outis.consent.ConsentGeometry
import dev.outis.consent.Hand
import dev.outis.consent.PalmPlace
import dev.outis.consent.SessionGallery
import dev.outis.consent.WhitelistStore
import dev.outis.detect.PlateWorker
import dev.outis.detect.YuNetFaceDetector
import dev.outis.detect.label
import dev.outis.geom.IntSize
import dev.outis.record.Recorder
import dev.outis.render.DebugBox
import dev.outis.render.DebugOverlay
import dev.outis.render.FrameBitmap
import dev.outis.render.FrameStats
import dev.outis.render.Stage
import dev.outis.render.SurfaceRenderer
import dev.outis.render.TrackState
import org.opencv.android.OpenCVLoader
import org.opencv.core.Core
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var renderer: SurfaceRenderer
    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor()

    // Solo se crean si OpenCV carga bien.
    private var detector: YuNetFaceDetector? = null
    private var classicDetector: HaarFaceDetector? = null
    private var pipeline: Pipeline? = null

    /** Modo clásico (Haar) en vez de YuNet. Se cambia desde "Depuración". */
    @Volatile
    private var classic = false
    private var camera: CameraController? = null

    // Solo se crea con Android 10 o superior (MediaStore sin permisos). Sin él, no hay botón de grabar.
    // Se usa SOLO desde el hilo de análisis: empezar, pintar y parar nunca se pisan.
    private var recorder: Recorder? = null

    // Solo los usa el hilo de análisis.
    private val converter = FrameConverter()
    private val frameBitmap = FrameBitmap()
    private val stats = FrameStats()
    private var lastFrameSize: IntSize? = null

    @Volatile
    private var debug = false

    /**
     * Giro horario del móvil (0, 90, 180, 270), según el sensor. La interfaz está fija en vertical, pero el
     * fotograma se endereza con este giro antes de detectar: en horizontal, YuNet no ve caras tumbadas.
     */
    @Volatile
    private var deviceRotation = 0

    private val orientationListener by lazy {
        object : OrientationEventListener(this@MainActivity) {
            override fun onOrientationChanged(orientation: Int) {
                deviceRotation = DeviceRotation.quarterTurn(orientation, deviceRotation, Config.ROTATION_HYSTERESIS_DEG)
            }
        }
    }

    private val requestCamera =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) camera?.start() else showStatus(getString(R.string.camera_permission_denied))
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        // La app dibuja de borde a borde: los controles se apartan de las barras del sistema.
        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
        renderer = SurfaceRenderer(binding.preview.holder)

        if (!OpenCVLoader.initLocal()) {
            Log.e(TAG, "No se pudo cargar OpenCV")
            showStatus(getString(R.string.opencv_failed))
            return
        }
        Log.i(TAG, "OpenCV ${Core.VERSION} cargado")

        val yunet = YuNetFaceDetector(Assets.copyToFiles(this, Config.YUNET_ASSET).absolutePath)
        detector = yunet
        classicDetector = HaarFaceDetector(
            Assets.copyToFiles(this, Config.HAAR_FRONTAL_ASSET).absolutePath,
            Assets.copyToFiles(this, Config.HAAR_PROFILE_ASSET).absolutePath,
        )
        // El modelo de matrículas no va en git (se exporta desde lab/): si falta, o es uno sin cabeza de vehículos,
        // solo se tapan caras, y se avisa. Las matrículas se buscan en su propio hilo (PlateWorker).
        val plates = try {
            PlateWorker(PlateFinder(PlateDetector(Assets.copyToFiles(this, Config.PLATE_CNN_ASSET).absolutePath)))
        } catch (e: Exception) {
            Log.w(TAG, "Sin modelo de matrículas (${Config.PLATE_CNN_ASSET})", e)
            toast(R.string.plates_missing)
            null
        }
        // Consentimiento (H6, H7). Los modelos no van en git: si falta SFace no hay lista blanca, y si falta el de
        // gestos no hay gesto. Sin ninguno, se tapa todo, como siempre.
        val sface = try {
            SFaceEmbedder(Assets.copyToFiles(this, Config.SFACE_ASSET).absolutePath)
        } catch (e: Exception) {
            Log.w(TAG, "Sin SFace (${Config.SFACE_ASSET}): no hay lista blanca", e)
            null
        }
        // MediaPipe se crea en el hilo del consentimiento (ConsentWorker); aquí solo se mira si está su modelo.
        val gesture = try {
            assets.open(Config.GESTURE_ASSET).close()
            true
        } catch (e: Exception) {
            Log.w(TAG, "Sin el modelo de gestos (${Config.GESTURE_ASSET}): no hay gesto", e)
            false
        }
        if (sface == null || !gesture) toast(R.string.consent_missing)
        val store = WhitelistStore(java.io.File(filesDir, WHITELIST_FILE))
        val consentWorker = if (sface != null || gesture) ConsentWorker(this, sface, gesture) else null
        pipeline = Pipeline(yunet, plates, consentWorker, store).also { p ->
            p.onEnrollment = { e, status -> runOnUiThread { showEnrollment(e, status) } }
        }
        camera = CameraController(this, this, analysisExecutor, ::analyze) { e ->
            Log.e(TAG, "Error de cámara", e)
            showStatus(getString(R.string.camera_error))
        }
        if (Recorder.isSupported) {
            recorder = Recorder(this) { onAnalysisThread { stopRecording(interrupted = true) } }
        }
        setupControls(yunet)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            camera?.start()
        } else {
            requestCamera.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onResume() {
        super.onResume()
        if (orientationListener.canDetectOrientation()) orientationListener.enable()
    }

    override fun onPause() {
        super.onPause()
        orientationListener.disable()
    }

    override fun onStop() {
        super.onStop()
        // Al salir de la app, la cámara deja de dar fotogramas: se cierra el vídeo con lo grabado hasta aquí.
        onAnalysisThread { stopRecording(interrupted = false) }
    }

    override fun onDestroy() {
        super.onDestroy()
        analysisExecutor.shutdown()   // lo que ya esté en cola (por ejemplo, parar la grabación) se ejecuta igual
        pipeline?.close()             // y el hilo de matrículas
    }

    /** Hilo de análisis: un fotograma de la cámara → anonimizado → pantalla. */
    private fun analyze(image: ImageProxy) {
        val pipeline = pipeline ?: return image.close()
        try {
            var t = System.nanoTime()
            // Se lee una sola vez: el giro con que se endereza el fotograma es el mismo con que se pinta.
            val rotation = deviceRotation
            // Se copia el fotograma y se libera el ImageProxy cuanto antes, para que CameraX pueda seguir.
            val rgba = image.use { converter.toRgba(it, mirror = camera?.isFront == true, rotation = rotation) }
            stats.mark(Stage.CONVERT, t)

            pipeline.process(rgba, stats)
            stats.threshold = detector?.scoreThreshold ?: 0f
            stats.classic = classic
            lastFrameSize = IntSize(rgba.cols(), rgba.rows())

            // El mismo bitmap anonimizado va a la pantalla y al vídeo. El overlay de depuración solo a la pantalla.
            t = System.nanoTime()
            val frame = frameBitmap.from(rgba)
            renderer.draw(frame, if (debug) debugOverlay(pipeline) else null, rotation)
            t = stats.mark(Stage.DRAW, t)
            recordFrame(frame)
            stats.mark(Stage.RECORD, t)
            stats.frameDone()
        } catch (e: Exception) {
            // Fail-closed: si algo falla, este fotograma NO se pinta ni se graba. Nunca se muestra el crudo.
            Log.e(TAG, "Fotograma descartado", e)
        }
    }

    // --- Grabación: todo en el hilo de análisis, entre fotograma y fotograma ---

    private fun onAnalysisThread(task: () -> Unit) {
        if (recorder != null && !analysisExecutor.isShutdown) analysisExecutor.execute(task)
    }

    private fun recordFrame(frame: Bitmap) {
        val rec = recorder ?: return
        if (!rec.isRecording) return
        try {
            rec.draw(frame)
        } catch (e: Exception) {
            Log.e(TAG, "Error pintando en la grabación", e)
            stopRecording(interrupted = true)
        }
    }

    private fun toggleRecording() {
        val rec = recorder ?: return
        if (rec.isRecording) return stopRecording(interrupted = false)
        try {
            val size = checkNotNull(lastFrameSize) { "Aún no ha llegado ningún fotograma" }
            rec.start(size.width, size.height)
            runOnUiThread { showRecording(true) }
        } catch (e: Exception) {
            Log.e(TAG, "No se pudo empezar a grabar", e)
            runOnUiThread {
                showRecording(false)
                toast(R.string.record_failed)
            }
        }
    }

    private fun stopRecording(interrupted: Boolean) {
        val rec = recorder ?: return
        if (!rec.isRecording) return
        val uri = try {
            rec.stop()
        } catch (e: Exception) {
            Log.e(TAG, "No se pudo cerrar el vídeo", e)
            null
        }
        val message = when {
            uri == null -> R.string.record_failed
            interrupted -> R.string.record_interrupted
            else -> R.string.record_saved
        }
        runOnUiThread {
            showRecording(false)
            toast(message)
        }
    }

    /** Hilo principal. */
    private fun showRecording(recording: Boolean) {
        binding.record.isEnabled = true
        binding.record.text = getString(if (recording) R.string.record_stop else R.string.record_start)
        binding.recordIndicator.isVisible = recording
        if (recording) {
            binding.recordIndicator.base = SystemClock.elapsedRealtime()
            binding.recordIndicator.start()
        } else {
            binding.recordIndicator.stop()
        }
    }

    private fun toast(@StringRes text: Int) = Toast.makeText(this, text, Toast.LENGTH_SHORT).show()

    /**
     * Hilo de análisis: estadísticas y, por cada track, lo que se está tapando con su id. Verde = detectado
     * por YuNet; cian = seguido por flujo o NCC (con los fotogramas que lleva sin YuNet); naranja = predicho
     * (con los fotogramas que lleva sin medirse); blanco = destapado con consentimiento. Con el consentimiento,
     * cada cara tapada dice cuánto lleva la palma y si está de lado (entonces la palma no cuenta), y cada mano que
     * ve MediaPipe sale en amarillo con su gesto, su puntuación y, si es una palma abierta, si cuenta y por qué no.
     */
    private fun debugOverlay(pipeline: Pipeline): DebugOverlay {
        val tracker = pipeline.tracker
        val flow = pipeline.useFaceFlow
        val consent = pipeline.consent
        val now = System.nanoTime() / 1_000_000
        val boxes = tracker.tracks.map { t ->
            val palm = consent.palmProgressMs(t.id, now)?.let { " palma %.1f/%.0f s".format(it / 1000f, Config.PALM_HOLD_MS / 1000f) }.orEmpty()
            val side = if (consent.frontal(t.id) == false) " de lado" else ""
            val (label, state) = when (val c = consent.consent(t.id)) {
                Consent.Gesture -> "#${t.id} destapada (gesto)" to TrackState.VISIBLE
                is Consent.Whitelisted -> {
                    val who = if (SessionGallery.isSessionId(c.personId)) "recordada (gesto)" else pipeline.personName(c.personId) ?: "?"
                    "#${t.id} destapada: $who" to TrackState.VISIBLE
                }
                null -> when {
                !t.isLost -> "#${t.id}$palm$side" to TrackState.DETECTED
                t.isRelocalized && flow -> "#${t.id} flujo ${t.misses}/${Config.FACE_FLOW_MAX_MISSES}$palm$side" to TrackState.RELOCALIZED
                t.isRelocalized -> "#${t.id} NCC ${t.misses}/${Config.TRACK_NCC_MAX_AGE}" to TrackState.RELOCALIZED
                else -> "#${t.id} perdido ${t.sinceMeasured}/${Config.TRACK_MAX_AGE}$palm" to TrackState.PREDICTED
                }
            }
            DebugBox(tracker.coverBox(t), label, state)
        }
        val faceBoxes = tracker.tracks.map { it.box }
        val hands = pipeline.lastHands.map { h ->
            val why = when {
                h.isOpenPalm -> when (ConsentGeometry.palmPlace(h.center, faceBoxes)) {
                    PalmPlace.BESIDE_ONE -> "cuenta"
                    PalmPlace.OVER_FACE -> "sobre la cara"
                    PalmPlace.AMBIGUOUS -> "junto a dos caras"
                    PalmPlace.AWAY -> "lejos de la cara"
                }
                h.gesture == Hand.OPEN_PALM -> "puntuación < %.2f".format(Config.PALM_MIN_SCORE)
                else -> null
            }
            DebugBox(h.box, "${h.gesture} %.2f".format(h.score) + (why?.let { " · $it" } ?: ""), TrackState.HAND)
        }
        val pt = pipeline.plateTracker
        val plates = pt.tracks.map { t ->
            val label = if (t.lostFrames > 0) "M#${t.id} sin flujo ${t.lostFrames}/${Config.FLOW_MAX_LOST}" else "M#${t.id}"
            DebugBox(pt.coverBox(t), label, TrackState.PLATE)
        }
        val cars = pipeline.lastCars.map { DebugBox(it.box, it.label, TrackState.CAR) }
        return DebugOverlay(stats.lines(), cars + boxes + plates + hands)
    }

    private fun setupControls(yunet: YuNetFaceDetector) {
        binding.switchCamera.setOnClickListener { camera?.switchCamera() }

        binding.record.isVisible = recorder != null
        binding.recordIndicator.format = getString(R.string.record_indicator)
        binding.record.setOnClickListener {
            binding.record.isEnabled = false   // hasta que el hilo de análisis haya empezado o parado
            onAnalysisThread(::toggleRecording)
        }
        // "Depuración" enciende las cajas y las estadísticas, con los ajustes plegados: así se ve la imagen entera.
        // Los ajustes se despliegan con su pestaña.
        binding.debugToggle.setOnClickListener {
            debug = !debug
            binding.debugPanel.isVisible = debug
            showDebugSettings(false)
        }
        binding.debugHeader.setOnClickListener { showDebugSettings(!binding.debugControls.isVisible) }

        // Lista blanca: alta (con consentimiento explícito) y borrado. Solo si está SFace.
        binding.whitelistButton.isVisible = pipeline?.canRecognize == true
        binding.whitelistButton.setOnClickListener { showWhitelist() }
        binding.enrollStatus.setOnClickListener { cancelEnrollment() }

        // Consentimiento sí/no: con "no", se tapa todo (también a quien esté en la lista blanca).
        binding.consentMode.isVisible = pipeline?.useConsent == true
        binding.consentMode.text = getString(R.string.consent_on)
        binding.consentMode.setOnClickListener {
            val p = pipeline ?: return@setOnClickListener
            p.useConsent = !p.useConsent
            binding.consentMode.text = getString(if (p.useConsent) R.string.consent_on else R.string.consent_off)
        }

        binding.thresholdBar.progress = (yunet.scoreThreshold * 100).toInt()
        binding.thresholdLabel.text = getString(R.string.threshold_label, yunet.scoreThreshold)
        binding.thresholdBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(bar: SeekBar, progress: Int, fromUser: Boolean) {
                yunet.scoreThreshold = progress / 100f
                binding.thresholdLabel.text = getString(R.string.threshold_label, yunet.scoreThreshold)
            }

            override fun onStartTrackingTouch(bar: SeekBar) = Unit
            override fun onStopTrackingTouch(bar: SeekBar) = Unit
        })

        binding.detectSize.text = getString(R.string.detect_size, Config.DETECT_LONG_SIDE)
        binding.detectSize.setOnClickListener {
            val p = pipeline ?: return@setOnClickListener
            val options = Config.DETECT_LONG_SIDE_OPTIONS
            val next = options[(options.indexOf(p.detectLongSide) + 1) % options.size]
            p.detectLongSide = next
            binding.detectSize.text = getString(R.string.detect_size, next)
        }

        // YuNet ↔ modo clásico. Cada uno arranca con su resolución de detección por defecto (las tres
        // cascadas a 640 px serían demasiado lentas); luego se puede cambiar con el botón de arriba.
        binding.detectMode.text = getString(R.string.detect_mode_yunet)
        binding.detectMode.setOnClickListener {
            val p = pipeline ?: return@setOnClickListener
            val haar = classicDetector ?: return@setOnClickListener
            classic = !classic
            p.detector = if (classic) haar else yunet
            p.detectLongSide = if (classic) Config.CLASSIC_DETECT_LONG_SIDE else Config.DETECT_LONG_SIDE
            binding.detectSize.text = getString(R.string.detect_size, p.detectLongSide)
            binding.detectMode.text = getString(if (classic) R.string.detect_mode_classic else R.string.detect_mode_yunet)
            binding.classicWarning.isVisible = classic
            binding.thresholdBar.isEnabled = !classic   // el umbral es de YuNet
        }

        // Caras: detector cada FACE_DETECT_EVERY fotogramas + flujo óptico (por defecto), o en cada fotograma.
        // Con el flujo, la NCC no se usa: su botón se desactiva.
        binding.faceFlowMode.text = faceFlowLabel(Config.FACE_USE_FLOW)
        binding.trackerMode.isEnabled = !Config.FACE_USE_FLOW
        binding.faceFlowMode.setOnClickListener {
            val p = pipeline ?: return@setOnClickListener
            p.useFaceFlow = !p.useFaceFlow
            binding.faceFlowMode.text = faceFlowLabel(p.useFaceFlow)
            binding.trackerMode.isEnabled = !p.useFaceFlow
        }

        // NCC (tracker v2) sí/no, para comparar en directo. Por defecto, no (Config.TRACK_USE_NCC).
        binding.trackerMode.text = getString(if (Config.TRACK_USE_NCC) R.string.tracker_v2 else R.string.tracker_v1)
        binding.trackerMode.setOnClickListener {
            val p = pipeline ?: return@setOnClickListener
            p.useNcc = !p.useNcc
            binding.trackerMode.text = getString(if (p.useNcc) R.string.tracker_v2 else R.string.tracker_v1)
        }

        // Movimiento de cámara (tracker v3) sí/no. Por defecto, no (Config.TRACK_USE_CAMERA_MOTION).
        binding.cameraMotionMode.text =
            getString(if (Config.TRACK_USE_CAMERA_MOTION) R.string.camera_motion_on else R.string.camera_motion_off)
        // Matrículas sí/no (solo si su modelo está en assets/models/).
        binding.platesMode.isVisible = pipeline?.usePlates == true
        binding.platesMode.text = getString(R.string.plates_on)
        binding.platesMode.setOnClickListener {
            val p = pipeline ?: return@setOnClickListener
            p.usePlates = !p.usePlates
            binding.platesMode.text = getString(if (p.usePlates) R.string.plates_on else R.string.plates_off)
        }

        binding.cameraMotionMode.setOnClickListener {
            val p = pipeline ?: return@setOnClickListener
            p.useCameraMotion = !p.useCameraMotion
            binding.cameraMotionMode.text =
                getString(if (p.useCameraMotion) R.string.camera_motion_on else R.string.camera_motion_off)
        }
    }

    /** Hilo principal. Despliega o pliega los ajustes de "Depuración" (las cajas se siguen viendo igual). */
    private fun showDebugSettings(open: Boolean) {
        binding.debugControls.isVisible = open
        binding.debugHeader.setText(if (open) R.string.debug_settings_hide else R.string.debug_settings_show)
    }

    private fun faceFlowLabel(on: Boolean): String =
        if (on) getString(R.string.face_flow_on, Config.FACE_DETECT_EVERY) else getString(R.string.face_flow_off)

    // --- Lista blanca (hilo principal) ---

    /**
     * Las personas dadas de alta: tocar una la borra (tras confirmarlo). "Dar de alta" empieza un alta. Si la
     * galería del gesto (en memoria) recuerda a alguien, "Olvidar gestos" la vacía.
     */
    private fun showWhitelist() {
        val p = pipeline ?: return
        val store = p.whitelist ?: return
        val people = store.current.people
        val names = people.map { getString(R.string.whitelist_item, it.name) }.toTypedArray()
        val remembered = p.galleryPeople
        AlertDialog.Builder(this)
            .setTitle(if (people.isEmpty()) R.string.whitelist_empty else R.string.whitelist_title)
            .setItems(names) { _, i -> confirmRemove(people[i].id, people[i].name) }
            .setPositiveButton(R.string.whitelist_add) { _, _ -> askEnrollmentConsent() }
            .setNegativeButton(R.string.close, null)
            .apply {
                if (remembered > 0) setNeutralButton(getString(R.string.gallery_forget, remembered)) { _, _ ->
                    pipeline?.forgetGestures()
                    toast(R.string.gallery_forgotten)
                }
            }
            .show()
    }

    private fun confirmRemove(personId: Int, name: String) {
        AlertDialog.Builder(this)
            .setMessage(getString(R.string.whitelist_remove_confirm, name))
            .setPositiveButton(R.string.whitelist_remove) { _, _ ->
                try {
                    pipeline?.whitelist?.remove(personId)
                    toast(R.string.whitelist_removed)
                } catch (e: Exception) {
                    Log.e(TAG, "No se pudo borrar de la lista blanca", e)
                    toast(R.string.whitelist_save_failed)
                }
            }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    /** El consentimiento explícito, antes de capturar nada (principio 6). */
    private fun askEnrollmentConsent() {
        val nameField = EditText(this).apply { hint = getString(R.string.whitelist_name_hint) }
        AlertDialog.Builder(this)
            .setTitle(R.string.whitelist_add)
            .setMessage(R.string.whitelist_consent_text)
            .setView(nameField)
            .setPositiveButton(R.string.whitelist_accept) { _, _ ->
                val name = nameField.text.toString().trim()
                if (name.isEmpty()) return@setPositiveButton toast(R.string.whitelist_name_missing)
                pipeline?.enrollment = Enrollment(name, System.nanoTime() / 1_000_000)
                binding.enrollStatus.text = getString(R.string.enroll_look, 0, Config.ENROLL_SAMPLES)
                binding.enrollStatus.isVisible = true
            }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    private fun cancelEnrollment() {
        pipeline?.enrollment = null
        binding.enrollStatus.isVisible = false
    }

    /** Cada paso del alta (lo envía el Pipeline). Al terminar, se guardan las firmas; nada antes. */
    private fun showEnrollment(e: Enrollment, status: Enrollment.Status) {
        val p = pipeline ?: return
        if (p.enrollment !== e) return   // cancelada
        when (status) {
            is Enrollment.Status.Waiting -> binding.enrollStatus.text = getString(
                when (status.reason) {
                    Enrollment.Reason.NO_FACE -> R.string.enroll_no_face
                    Enrollment.Reason.SEVERAL_FACES -> R.string.enroll_several_faces
                    Enrollment.Reason.NOT_FRONTAL -> R.string.enroll_not_frontal
                    Enrollment.Reason.TOO_FAR -> R.string.enroll_too_far
                },
            )
            is Enrollment.Status.Capturing ->
                binding.enrollStatus.text = getString(R.string.enroll_look, status.samples, Config.ENROLL_SAMPLES)
            is Enrollment.Status.Done -> {
                p.enrollment = null
                binding.enrollStatus.isVisible = false
                try {
                    p.whitelist?.add(e.name, status.embeddings, System.currentTimeMillis())
                    Toast.makeText(this, getString(R.string.enroll_done, e.name), Toast.LENGTH_SHORT).show()
                } catch (ex: Exception) {
                    Log.e(TAG, "No se pudo guardar el alta", ex)
                    toast(R.string.whitelist_save_failed)
                }
            }
            Enrollment.Status.TimedOut -> {
                p.enrollment = null
                binding.enrollStatus.isVisible = false
                toast(R.string.enroll_timeout)
            }
        }
    }

    private fun showStatus(text: String) {
        binding.status.text = text
        binding.status.isVisible = true
    }

    private companion object {
        const val TAG = "Outis"
        const val WHITELIST_FILE = "whitelist.bin"
    }
}
