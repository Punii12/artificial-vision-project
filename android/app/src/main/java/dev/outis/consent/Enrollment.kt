package dev.outis.consent

import dev.outis.Config

// Kotlin puro: se testea con JUnit en el PC.

/**
 * Dar de alta a una persona en la lista blanca (CLAUDE.md §5.4): con su consentimiento explícito (lo pide la
 * interfaz antes de crear esto), se reúnen ENROLL_SAMPLES firmas de su cara, de frente, con ENROLL_SPACING_MS
 * entre ellas, en ENROLL_TIMEOUT_MS como mucho. Solo vale si hay UNA cara en plano: con dos, no sabríamos de
 * quién es la firma. Si las firmas no se parecen entre sí (puede haber cambiado la persona), se empieza de nuevo.
 *
 * No se guarda ninguna imagen: solo las firmas, y solo si el alta termina bien.
 */
class Enrollment(val name: String, private val startMs: Long) {

    sealed interface Status {
        /** Esperando: no hay exactamente una cara, o no mira de frente, o está demasiado lejos. */
        data class Waiting(val reason: Reason, val samples: Int) : Status

        /** Una firma más. */
        data class Capturing(val samples: Int) : Status

        /** Terminado: estas son las firmas. */
        class Done(val embeddings: List<FloatArray>) : Status

        /** No se ha podido en ENROLL_TIMEOUT_MS. */
        data object TimedOut : Status
    }

    enum class Reason { NO_FACE, SEVERAL_FACES, NOT_FRONTAL, TOO_FAR }

    private val samples = ArrayList<FloatArray>()
    private var lastSampleMs = Long.MIN_VALUE / 2

    /** Ya terminado (bien o por tiempo): no admite más. */
    var finished = false
        private set

    /**
     * Un fotograma clave: `faces` caras detectadas; de la única (si la hay), su ancho en px del fotograma, si está
     * de frente y su firma (null si no se ha podido calcular).
     */
    fun offer(nowMs: Long, faces: Int, faceWidth: Float, frontal: Boolean, embedding: FloatArray?): Status {
        check(!finished) { "El alta ya ha terminado" }
        if (nowMs - startMs > Config.ENROLL_TIMEOUT_MS) {
            finished = true
            return Status.TimedOut
        }
        val reason = when {
            faces == 0 -> Reason.NO_FACE
            faces > 1 -> Reason.SEVERAL_FACES
            faceWidth < Config.ENROLL_MIN_FACE_PX -> Reason.TOO_FAR
            !frontal || embedding == null -> Reason.NOT_FRONTAL
            else -> null
        }
        if (reason != null) {
            // Con dos caras en plano no se puede seguir sumando firmas: podrían ser de otra persona.
            if (reason == Reason.SEVERAL_FACES) samples.clear()
            return Status.Waiting(reason, samples.size)
        }
        if (nowMs - lastSampleMs < Config.ENROLL_SPACING_MS) return Status.Capturing(samples.size)
        if (samples.any { Whitelist.cosine(it, embedding!!) < Config.ENROLL_MIN_SELF_SIMILARITY }) samples.clear()
        samples += embedding!!.copyOf()
        lastSampleMs = nowMs
        if (samples.size >= Config.ENROLL_SAMPLES) {
            finished = true
            return Status.Done(samples.toList())
        }
        return Status.Capturing(samples.size)
    }
}
