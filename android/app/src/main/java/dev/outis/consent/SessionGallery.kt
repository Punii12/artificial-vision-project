package dev.outis.consent

import dev.outis.Config

// Kotlin puro: se testea con JUnit en el PC.

/**
 * La galería del gesto (CLAUDE.md §5.4, principio 6): quien da su consentimiento con la palma queda recordado,
 * para que, si sale de plano o se tapa la cara un momento y vuelve, SFace lo reconozca sin repetir el gesto.
 * Vive solo en memoria: no se escribe nada en disco, y se pierde al cerrar la app (o con "Olvidar gestos").
 *
 * Mientras un track tiene el consentimiento del gesto, se guardan hasta `samples` firmas suyas, con `spacingMs`
 * entre ellas. La primera, tal cual; las siguientes, solo si se parecen (≥ `threshold`) a alguna de las que ya
 * tiene: si el tracker saltara a otra cara, la firma de la otra persona no se guarda.
 *
 * Las personas recordadas tienen ids negativos (-1, -2…), para no chocar con los de la lista blanca (positivos),
 * y no se reutilizan nunca. Como mucho `maxPeople`: al llegar, se olvida la más antigua.
 *
 * Uso desde un solo hilo (el de análisis).
 */
class SessionGallery(
    private val samples: Int = Config.GALLERY_SAMPLES,
    private val spacingMs: Long = Config.GALLERY_SPACING_MS,
    private val maxPeople: Int = Config.GALLERY_MAX_PEOPLE,
    private val threshold: Float = Config.SFACE_COSINE_THRESHOLD,
) {
    private class Entry(val id: Int) {
        val embeddings = ArrayList<FloatArray>()
        var lastMs = 0L
    }

    private val people = ArrayDeque<Entry>()      // la más antigua, primero
    private val byTrack = HashMap<Int, Entry>()   // track con el gesto → a quién se le añaden sus firmas
    private var nextId = -1

    val size: Int get() = people.size
    val isEmpty: Boolean get() = people.isEmpty()

    fun contains(personId: Int): Boolean = people.any { it.id == personId }

    /** Si al track `trackId` (que tiene el consentimiento del gesto) le hace falta otra firma a esta hora. */
    fun wants(trackId: Int, nowMs: Long): Boolean {
        val e = byTrack[trackId] ?: return true
        return e.embeddings.size < samples && nowMs - e.lastMs >= spacingMs
    }

    /**
     * Una firma del track `trackId`, que tiene el consentimiento del gesto. La primera crea a la persona; las
     * siguientes se añaden si hacen falta y se parecen a las que ya tiene. Devuelve si se ha guardado.
     */
    fun add(trackId: Int, embedding: FloatArray, nowMs: Long): Boolean {
        val known = byTrack[trackId]
        if (known != null) {
            if (!wants(trackId, nowMs)) return false
            if (known.embeddings.none { Whitelist.cosine(it, embedding) >= threshold }) return false
            known.embeddings += embedding.copyOf()
            known.lastMs = nowMs
            return true
        }
        if (people.size >= maxPeople) {
            val oldest = people.removeFirst()
            byTrack.values.removeAll { it === oldest }
        }
        val e = Entry(nextId--)
        e.embeddings += embedding.copyOf()
        e.lastMs = nowMs
        people.addLast(e)
        byTrack[trackId] = e
        return true
    }

    /** La persona recordada más parecida a `query`, si pasa el umbral (cuenta su firma más parecida), o null. */
    fun best(query: FloatArray): Match? {
        var best: Match? = null
        for (p in people) {
            val s = p.embeddings.maxOf { Whitelist.cosine(query, it) }
            if (s >= threshold && (best == null || s > best.similarity)) best = Match(p.id, s)
        }
        return best
    }

    /** Solo se recuerda a qué persona va cada track mientras el track vive: así no crece. */
    fun retainTracks(alive: Set<Int>) {
        byTrack.keys.retainAll(alive)
    }

    fun clear() {
        people.clear()
        byTrack.clear()
    }

    companion object {
        /** Si `personId` es de alguien recordado por el gesto (y no de la lista blanca). */
        fun isSessionId(personId: Int): Boolean = personId < 0
    }
}
