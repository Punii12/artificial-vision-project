package dev.outis.render

import dev.outis.Config
import dev.outis.geom.IntSize

/** Etapas del fotograma que se cronometran para el overlay de depuración. */
enum class Stage(val label: String) {
    CONVERT("conv"),
    PREPARE("prep"),
    DETECT("det"),
    MOTION("cam"),
    CONSENT("cons"),
    PLATES("mat"),
    TRACK("trk"),
    PIXELATE("pix"),
    DRAW("dib"),
    RECORD("rec"),
}

/**
 * Tiempos por etapa (ms) y fps, suavizados con una media móvil exponencial.
 * Se escribe y se lee desde el hilo de análisis.
 */
class FrameStats {

    private val stageMs = FloatArray(Stage.entries.size)
    private var frameMs = 0f
    private var lastFrameNs = 0L

    /** Caras que detectó YuNet en el último fotograma clave. */
    var faces = 0

    /**
     * Caras con flujo óptico (YuNet cada FACE_DETECT_EVERY fotogramas) y si este fotograma lo ha sido. En cuántos
     * fotogramas se ejecuta YuNet de verdad (suavizado): si el flujo de alguna cara falla, también en el siguiente,
     * así que con muchas caras puede acercarse al 100 %.
     */
    var faceFlow = false
    var keyframe = true
        set(value) {
            field = value
            keyframeShare += SMOOTHING * ((if (value) 1f else 0f) - keyframeShare)
        }
    private var keyframeShare = 1f

    /** Caras destapadas con consentimiento (gesto o lista blanca) en este fotograma. */
    var visibleFaces = 0

    /** Lo que tardó el último trabajo del consentimiento en su hilo (SFace, MediaPipe), y dónde corre MediaPipe. */
    var consentMs = 0f
    var palmsOn: String? = null
    var tracks = 0
    var lostTracks = 0
    var nccTracks = 0

    /** Inliers de RANSAC del movimiento de la cámara (tracker v3); −1 si está apagado. */
    var motionInliers = -1

    /** Matrículas que se están tapando (tracks); −1 si las matrículas están apagadas o falta su modelo. */
    var plates = -1

    /** Vehículos en la última búsqueda de matrículas. */
    var cars = 0

    /** Lo que tardó la última búsqueda de matrículas en su hilo (la CNN de matrículas y vehículos), en ms. */
    var plateSearchMs = 0f
    var detectSize = IntSize(0, 0)
    var threshold = 0f
    var classic = false

    /** Anota el tiempo de `stage` desde `startNs` y devuelve el instante actual (para encadenar etapas). */
    fun mark(stage: Stage, startNs: Long): Long {
        val now = System.nanoTime()
        stageMs[stage.ordinal] = smooth(stageMs[stage.ordinal], (now - startNs) / 1e6f)
        return now
    }

    /** Llamar una vez por fotograma pintado. */
    fun frameDone() {
        val now = System.nanoTime()
        if (lastFrameNs != 0L) frameMs = smooth(frameMs, (now - lastFrameNs) / 1e6f)
        lastFrameNs = now
    }

    val fps: Float get() = if (frameMs > 0f) 1000f / frameMs else 0f

    fun lines(): List<String> = listOf(
        "%.1f fps".format(fps),
        Stage.entries.joinToString(" · ") { "${it.label} %.1f".format(stageMs[it.ordinal]) } + " ms",
        "$faces caras · det ${detectSize.width}×${detectSize.height} · " +
            (if (classic) "clásico (Haar)" else "YuNet, umbral %.2f".format(threshold)) +
            (if (faceFlow) " · cada ${Config.FACE_DETECT_EVERY} + flujo (YuNet en el %.0f %%)".format(100 * keyframeShare)
            else " · cada fotograma"),
        "$tracks tracks · $visibleFaces destapadas · $lostTracks sin detección ($nccTracks seguidos por ${if (faceFlow) "flujo" else "NCC"})",
        if (motionInliers < 0) "cámara: no" else "cámara: $motionInliers inliers",
        "consentimiento: hilo %.0f ms · manos: %s".format(consentMs, palmsOn ?: "-"),
        if (plates < 0) "matrículas: no" else
            "matrículas: $plates · $cars vehículos · búsqueda %.0f ms".format(plateSearchMs),
    )

    private fun smooth(old: Float, new: Float) = if (old == 0f) new else old + SMOOTHING * (new - old)

    private companion object {
        const val SMOOTHING = 0.1f
    }
}
