package dev.outis.consent

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.gesturerecognizer.GestureRecognizer
import dev.outis.Config
import dev.outis.geom.Box
import org.opencv.android.Utils
import org.opencv.core.Mat
import java.io.Closeable

/**
 * Manos con el Gesture Recognizer de MediaPipe (Apache 2.0): detecta las manos, sus 21 puntos y su gesto.
 * Devuelve todas las que ve, con su gesto y su puntuación (`Hand`); cuáles cuentan como palma abierta lo decide
 * `Hand.isOpenPalm`. Todo en px del fotograma.
 *
 * En modo VIDEO: una mano ya encontrada se sigue con sus puntos del resultado anterior, en vez de buscarla desde
 * cero cada vez (modo IMAGE). Así se pierde menos, que con el gesto importa: hay que verla 3 s seguidos.
 *
 * `delegate`: GPU (varias veces más rápido en el móvil, y deja la CPU libre) o CPU. Crear y usar desde el mismo
 * hilo (el de ConsentWorker): con la GPU, MediaPipe lo prefiere así.
 */
class PalmFinder(context: Context, val delegate: Delegate) : Closeable {

    private val recognizer = GestureRecognizer.createFromOptions(
        context,
        GestureRecognizer.GestureRecognizerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath(Config.GESTURE_ASSET).setDelegate(delegate).build())
            .setRunningMode(RunningMode.VIDEO)
            .setNumHands(MAX_HANDS)
            .build(),
    )

    /** En modo VIDEO, cada llamada necesita un instante (ms) mayor que el de la anterior. */
    private var lastTimestampMs = Long.MIN_VALUE

    /**
     * Las manos en `image` (el fotograma RGBA, sin pixelar, quizá reducido), en px del fotograma de frameW×frameH.
     * `nowMs`: un reloj que no va hacia atrás. El Bitmap que se le pasa a MediaPipe solo vive durante la búsqueda.
     */
    fun find(image: Mat, frameW: Int, frameH: Int, nowMs: Long): List<Hand> {
        val ts = maxOf(nowMs, lastTimestampMs + 1)
        lastTimestampMs = ts
        val bitmap = Bitmap.createBitmap(image.cols(), image.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(image, bitmap)
        val mp = BitmapImageBuilder(bitmap).build()
        try {
            val result = recognizer.recognizeForVideo(mp, ts)
            val hands = ArrayList<Hand>()
            for ((i, points) in result.landmarks().withIndex()) {
                if (points.size <= PALM_POINTS.max()) continue
                val top = result.gestures().getOrNull(i)?.firstOrNull()
                val xs = points.map { it.x() * frameW }
                val ys = points.map { it.y() * frameH }
                hands += Hand(
                    box = Box(xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()),
                    center = Palm(PALM_POINTS.map { xs[it] }.average().toFloat(), PALM_POINTS.map { ys[it] }.average().toFloat()),
                    gesture = top?.categoryName() ?: NO_GESTURE,
                    score = top?.score() ?: 0f,
                )
            }
            return hands
        } finally {
            mp.close()
            if (!bitmap.isRecycled) bitmap.recycle()
        }
    }

    override fun close() = recognizer.close()

    private companion object {
        const val MAX_HANDS = 4
        const val NO_GESTURE = "None"

        /** Muñeca y nudillos de la base de los dedos (índices de los 21 puntos de la mano de MediaPipe). */
        val PALM_POINTS = listOf(0, 5, 9, 13, 17)
    }
}
