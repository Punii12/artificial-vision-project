package dev.outis.consent

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.gesturerecognizer.GestureRecognizer
import dev.outis.Config
import org.opencv.android.Utils
import org.opencv.core.Mat
import java.io.Closeable

/**
 * Palmas abiertas con el Gesture Recognizer de MediaPipe (Apache 2.0): detecta las manos, sus 21 puntos y su
 * gesto. Se queda con las de gesto "Open_Palm" (≥ PALM_MIN_SCORE) y devuelve el centro de cada palma (la media de
 * la muñeca y la base de los cuatro dedos), en px del fotograma.
 *
 * `delegate`: GPU (varias veces más rápido en el móvil, y deja la CPU libre) o CPU. Crear y usar desde el mismo
 * hilo (el de ConsentWorker): con la GPU, MediaPipe lo prefiere así.
 */
class PalmFinder(context: Context, val delegate: Delegate) : Closeable {

    private val recognizer = GestureRecognizer.createFromOptions(
        context,
        GestureRecognizer.GestureRecognizerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath(Config.GESTURE_ASSET).setDelegate(delegate).build())
            .setRunningMode(RunningMode.IMAGE)
            .setNumHands(MAX_HANDS)
            .build(),
    )

    /**
     * Palmas en `small` (el fotograma RGBA reducido, sin pixelar), en px del fotograma de frameW×frameH. El Bitmap
     * que se le pasa a MediaPipe solo vive durante la búsqueda.
     */
    fun find(small: Mat, frameW: Int, frameH: Int): List<Palm> {
        val bitmap = Bitmap.createBitmap(small.cols(), small.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(small, bitmap)
        val image = BitmapImageBuilder(bitmap).build()
        try {
            val result = recognizer.recognize(image)
            val palms = ArrayList<Palm>()
            for ((i, gestures) in result.gestures().withIndex()) {
                val top = gestures.firstOrNull() ?: continue
                if (top.categoryName() != OPEN_PALM || top.score() < Config.PALM_MIN_SCORE) continue
                val hand = result.landmarks().getOrNull(i) ?: continue
                if (hand.size <= PALM_POINTS.max()) continue
                val x = PALM_POINTS.map { hand[it].x() }.average().toFloat() * frameW
                val y = PALM_POINTS.map { hand[it].y() }.average().toFloat() * frameH
                palms += Palm(x, y)
            }
            return palms
        } finally {
            image.close()
            if (!bitmap.isRecycled) bitmap.recycle()
        }
    }

    override fun close() = recognizer.close()

    private companion object {
        const val OPEN_PALM = "Open_Palm"
        const val MAX_HANDS = 4

        /** Muñeca y nudillos de la base de los dedos (índices de los 21 puntos de la mano de MediaPipe). */
        val PALM_POINTS = listOf(0, 5, 9, 13, 17)
    }
}
