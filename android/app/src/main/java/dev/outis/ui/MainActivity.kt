package dev.outis.ui

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.widget.SeekBar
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
import dev.outis.camera.FrameConverter
import dev.outis.databinding.ActivityMainBinding
import dev.outis.detect.YuNetFaceDetector
import dev.outis.render.DebugBox
import dev.outis.render.DebugOverlay
import dev.outis.render.FrameStats
import dev.outis.render.Stage
import dev.outis.render.SurfaceRenderer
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
    private var pipeline: Pipeline? = null
    private var camera: CameraController? = null

    // Solo los usa el hilo de análisis.
    private val converter = FrameConverter()
    private val stats = FrameStats()

    @Volatile
    private var debug = false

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
        pipeline = Pipeline(yunet)
        camera = CameraController(this, this, analysisExecutor, ::analyze) { e ->
            Log.e(TAG, "Error de cámara", e)
            showStatus(getString(R.string.camera_error))
        }
        setupControls(yunet)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            camera?.start()
        } else {
            requestCamera.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        analysisExecutor.shutdown()
    }

    /** Hilo de análisis: un fotograma de la cámara → anonimizado → pantalla. */
    private fun analyze(image: ImageProxy) {
        val pipeline = pipeline ?: return image.close()
        try {
            var t = System.nanoTime()
            // Se copia el fotograma y se libera el ImageProxy cuanto antes, para que CameraX pueda seguir.
            val rgba = image.use { converter.toRgba(it, mirror = camera?.isFront == true) }
            stats.mark(Stage.CONVERT, t)

            pipeline.process(rgba, stats)
            stats.threshold = detector?.scoreThreshold ?: 0f

            t = System.nanoTime()
            renderer.draw(rgba, if (debug) debugOverlay(pipeline) else null)
            stats.mark(Stage.DRAW, t)
            stats.frameDone()
        } catch (e: Exception) {
            // Fail-closed: si algo falla, este fotograma NO se pinta. Nunca se muestra el crudo.
            Log.e(TAG, "Fotograma descartado", e)
        }
    }

    /** Hilo de análisis: estadísticas y, por cada track, lo que se está tapando con su id (naranja = perdido). */
    private fun debugOverlay(pipeline: Pipeline): DebugOverlay {
        val tracker = pipeline.tracker
        val boxes = tracker.tracks.map { t ->
            val label = if (t.isLost) "#${t.id} perdido ${t.misses}/${Config.TRACK_MAX_AGE}" else "#${t.id}"
            DebugBox(tracker.coverBox(t), label, t.isLost)
        }
        return DebugOverlay(stats.lines(), boxes)
    }

    private fun setupControls(yunet: YuNetFaceDetector) {
        binding.switchCamera.setOnClickListener { camera?.switchCamera() }
        binding.debugToggle.setOnClickListener {
            debug = !debug
            binding.debugPanel.isVisible = debug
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
    }

    private fun showStatus(text: String) {
        binding.status.text = text
        binding.status.isVisible = true
    }

    private companion object {
        const val TAG = "Outis"
    }
}
