package dev.outis.camera

import android.content.Context
import android.util.Log
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import dev.outis.Config
import java.util.concurrent.Executor

/**
 * Conecta la cámara con el analizador.
 *
 * Solo se usa el caso de uso ImageAnalysis: ni Preview ni VideoCapture, porque mostrarían
 * o grabarían la imagen sin anonimizar (principios 3 y 4).
 */
class CameraController(
    private val context: Context,
    private val owner: LifecycleOwner,
    private val executor: Executor,
    private val analyzer: ImageAnalysis.Analyzer,
    private val onError: (Exception) -> Unit,
) {
    @Volatile
    var lensFacing = CameraSelector.LENS_FACING_BACK
        private set

    val isFront: Boolean get() = lensFacing == CameraSelector.LENS_FACING_FRONT

    private var provider: ProcessCameraProvider? = null

    fun start() {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            try {
                provider = future.get()
                bind()
            } catch (e: Exception) {
                onError(e)
            }
        }, ContextCompat.getMainExecutor(context))
    }

    fun switchCamera() {
        val previous = lensFacing
        lensFacing = if (isFront) CameraSelector.LENS_FACING_BACK else CameraSelector.LENS_FACING_FRONT
        try {
            bind()
        } catch (e: Exception) {
            Log.w(TAG, "No se pudo cambiar de cámara", e)
            lensFacing = previous
            try {
                bind()
            } catch (e2: Exception) {
                onError(e2)
            }
        }
    }

    private fun bind() {
        val p = provider ?: return
        val resolution = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .setResolutionStrategy(
                ResolutionStrategy(
                    Size(Config.CAPTURE_WIDTH, Config.CAPTURE_HEIGHT),
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                )
            )
            .build()
        val analysis = ImageAnalysis.Builder()
            .setResolutionSelector(resolution)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .setOutputImageRotationEnabled(true)
            .build()
        analysis.setAnalyzer(executor, analyzer)

        p.unbindAll()
        val selector = CameraSelector.Builder().requireLensFacing(lensFacing).build()
        p.bindToLifecycle(owner, selector, analysis)
    }

    private companion object {
        const val TAG = "Outis"
    }
}
