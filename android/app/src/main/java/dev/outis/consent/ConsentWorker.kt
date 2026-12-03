package dev.outis.consent

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.mediapipe.tasks.core.Delegate
import dev.outis.detect.Detection
import org.opencv.core.Mat
import java.io.Closeable
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * El trabajo pesado del consentimiento (H6, H7), en un hilo aparte para no frenar el fotograma:
 * - las firmas de SFace de las caras que toca reconocer, y la del alta en curso;
 * - las manos y su gesto, con MediaPipe (en la GPU si se puede; si no, en la CPU).
 * Mientras tanto, las caras siguen tapadas: una respuesta que tarda solo retrasa que alguien se destape
 * (fail-closed). Si algo falla, se registra y no se destapa a nadie.
 *
 * Se usa desde el hilo de análisis, en cada fotograma: `poll()` (el último resultado, una vez) y, si está libre,
 * `offer(…)`. No acepta trabajo nuevo mientras haya un resultado sin recoger.
 *
 * `embedder`: SFace, o null (sin lista blanca). `gesture`: si está el modelo de MediaPipe. MediaPipe se crea en
 * el propio hilo la primera vez que hace falta (con la GPU, conviene crearlo y usarlo en el mismo hilo).
 */
class ConsentWorker(
    private val context: Context,
    private val embedder: SFaceEmbedder?,
    private val gesture: Boolean,
) : Closeable {

    /** Una cara que reconocer: el id de su track y su detección (en px de la imagen de detección). */
    class Face(val trackId: Int, val detection: Detection)

    /**
     * Lo hallado en el fotograma `frameIndex`: la firma de cada cara (por id de track), la del alta (o null), las
     * manos (o null si no se buscaron) y lo que tardó.
     */
    class Result(
        val frameIndex: Long,
        val embeddings: Map<Int, FloatArray>,
        val enrollEmbedding: FloatArray?,
        val hands: List<Hand>?,
        val ms: Float,
    )

    private val executor = Executors.newSingleThreadExecutor { r -> Thread(r, "outis-consentimiento") }
    private val busy = AtomicBoolean(false)
    private val result = AtomicReference<Result?>(null)

    // Copias del fotograma para el trabajo en curso. Solo las toca el hilo de trabajo mientras `busy`; el de
    // análisis, solo cuando no lo está (en `offer`).
    private val bgr = Mat()
    private val small = Mat()

    private var palmFinder: PalmFinder? = null
    @Volatile
    private var palmsFailed = false

    /** Dónde corre MediaPipe ("GPU", "CPU"), o null si aún no se ha creado o no hay gesto. Para el overlay. */
    @Volatile
    var palmsOn: String? = null
        private set

    val canRecognize: Boolean get() = embedder != null
    val canGesture: Boolean get() = gesture && !palmsFailed

    val isIdle: Boolean get() = !busy.get() && result.get() == null

    /** Hilo de análisis. El último resultado (una sola vez), o null. */
    fun poll(): Result? = result.getAndSet(null)

    /**
     * Hilo de análisis. Si está libre, copia lo necesario y empieza. `detectBgr` y `faces`/`enroll`: para SFace
     * (null/vacío si no toca); `smallRgba`: el fotograma reducido, para MediaPipe (null si no toca). Las caras
     * se copian antes de pixelar nada. Devuelve si lo ha cogido.
     */
    fun offer(
        frameIndex: Long,
        detectBgr: Mat?,
        faces: List<Face>,
        enroll: Detection?,
        smallRgba: Mat?,
        frameW: Int,
        frameH: Int,
    ): Boolean {
        val wantsSface = (faces.isNotEmpty() || enroll != null) && detectBgr != null && embedder != null
        val wantsPalms = smallRgba != null && canGesture
        if (!wantsSface && !wantsPalms) return false
        if (!busy.compareAndSet(false, true)) return false
        // El hilo de trabajo deja el resultado ANTES de soltar `busy`: si hemos cogido `busy`, ya se ve.
        if (result.get() != null) {
            busy.set(false)
            return false
        }
        if (wantsSface) detectBgr!!.copyTo(bgr)
        if (wantsPalms) smallRgba!!.copyTo(small)
        val jobFaces = if (wantsSface) faces.toList() else emptyList()
        val jobEnroll = if (wantsSface) enroll else null
        executor.execute {
            val t0 = System.nanoTime()
            var embeddings: Map<Int, FloatArray> = emptyMap()
            var enrollEmbedding: FloatArray? = null
            var hands: List<Hand>? = null
            try {
                val sface = embedder
                if (sface != null) {
                    embeddings = jobFaces.mapNotNull { f -> sface.embed(bgr, f.detection)?.let { f.trackId to it } }.toMap()
                    enrollEmbedding = jobEnroll?.let { sface.embed(bgr, it) }
                }
                if (wantsPalms) hands = palms()?.find(small, frameW, frameH, SystemClock.uptimeMillis())
            } catch (t: Throwable) {
                // Fail-closed: sin respuesta, nadie se destapa.
                Log.e(TAG, "Consentimiento: el trabajo ha fallado", t)
            } finally {
                result.set(Result(frameIndex, embeddings, enrollEmbedding, hands, (System.nanoTime() - t0) / 1e6f))
                busy.set(false)
            }
        }
        return true
    }

    /** MediaPipe, creado aquí (en el hilo de trabajo) la primera vez: en la GPU y, si no se puede, en la CPU. */
    private fun palms(): PalmFinder? {
        palmFinder?.let { return it }
        if (palmsFailed) return null
        for (delegate in listOf(Delegate.GPU, Delegate.CPU)) {
            try {
                return PalmFinder(context, delegate).also {
                    palmFinder = it
                    palmsOn = delegate.name
                }
            } catch (t: Throwable) {
                Log.w(TAG, "MediaPipe no ha podido arrancar en $delegate", t)
            }
        }
        palmsFailed = true
        return null
    }

    /** Termina el trabajo en curso (si hay) y cierra MediaPipe en su hilo. */
    override fun close() {
        executor.execute { palmFinder?.close() }
        executor.shutdown()
    }

    private companion object {
        const val TAG = "Outis"
    }
}
