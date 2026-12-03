package dev.outis.consent

import dev.outis.Config
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import kotlin.math.sqrt

/**
 * Una persona de la lista blanca: su nombre y sus firmas faciales (vectores de SFace, normalizados). Nunca una
 * foto: de una firma no se puede reconstruir la cara.
 */
class Person(val id: Int, val name: String, val createdMs: Long, val embeddings: List<FloatArray>)

/** Una cara reconocida: la persona de la lista blanca más parecida y su similitud (coseno). */
data class Match(val personId: Int, val similarity: Float)

/**
 * La lista blanca (CLAUDE.md §5.4, principio 6), inmutable: dar de alta o borrar devuelve otra. Solo contiene a
 * quien se ha dado de alta explícitamente desde la app. WhitelistStore la guarda en el almacenamiento interno.
 *
 * Kotlin puro: se testea con JUnit en el PC.
 */
class Whitelist(val people: List<Person> = emptyList(), private val nextId: Int = 1) {

    val isEmpty: Boolean get() = people.isEmpty()

    fun contains(personId: Int): Boolean = people.any { it.id == personId }

    fun name(personId: Int): String? = people.firstOrNull { it.id == personId }?.name

    /** Con una persona más (sus firmas se normalizan). */
    fun add(name: String, embeddings: List<FloatArray>, nowMs: Long): Whitelist {
        require(embeddings.isNotEmpty()) { "Hace falta al menos una firma" }
        val person = Person(nextId, name, nowMs, embeddings.map(::normalized))
        return Whitelist(people + person, nextId + 1)
    }

    /** Sin la persona `personId` (sus firmas desaparecen). */
    fun remove(personId: Int): Whitelist = Whitelist(people.filter { it.id != personId }, nextId)

    /**
     * La persona más parecida a la firma `query`, si pasa `threshold`: para cada persona cuenta su firma más
     * parecida. Null si nadie llega al umbral (o la lista está vacía).
     */
    fun best(query: FloatArray, threshold: Float = Config.SFACE_COSINE_THRESHOLD): Match? {
        val q = normalized(query)
        var best: Match? = null
        for (p in people) {
            val s = p.embeddings.maxOf { dot(q, it) }
            if (s >= threshold && (best == null || s > best.similarity)) best = Match(p.id, s)
        }
        return best
    }

    /** Formato binario: "OUTISWL1", siguiente id, número de personas y, por persona, id, nombre, fecha y firmas. */
    fun write(out: OutputStream) {
        val d = DataOutputStream(out)
        d.writeBytes(MAGIC)
        d.writeInt(nextId)
        d.writeInt(people.size)
        for (p in people) {
            d.writeInt(p.id)
            d.writeUTF(p.name)
            d.writeLong(p.createdMs)
            d.writeInt(p.embeddings.size)
            d.writeInt(p.embeddings.first().size)
            for (e in p.embeddings) for (v in e) d.writeFloat(v)
        }
        d.flush()
    }

    companion object {
        private const val MAGIC = "OUTISWL1"
        private const val MAX_DIM = 4096

        fun read(input: InputStream): Whitelist {
            val d = DataInputStream(input)
            val magic = ByteArray(MAGIC.length).also { d.readFully(it) }
            if (String(magic, Charsets.US_ASCII) != MAGIC) throw IOException("No es una lista blanca de Outis")
            val nextId = d.readInt()
            val n = d.readInt()
            val people = ArrayList<Person>(n)
            repeat(n) {
                val id = d.readInt()
                val name = d.readUTF()
                val created = d.readLong()
                val count = d.readInt()
                val dim = d.readInt()
                if (count !in 1..100 || dim !in 1..MAX_DIM) throw IOException("Lista blanca dañada")
                people += Person(id, name, created, List(count) { FloatArray(dim) { d.readFloat() } })
            }
            return Whitelist(people, nextId)
        }

        /** Similitud coseno entre dos firmas (las normaliza). */
        fun cosine(a: FloatArray, b: FloatArray): Float = dot(normalized(a), normalized(b))

        private fun dot(a: FloatArray, b: FloatArray): Float {
            require(a.size == b.size) { "Firmas de distinto tamaño" }
            var s = 0f
            for (i in a.indices) s += a[i] * b[i]
            return s
        }

        private fun normalized(v: FloatArray): FloatArray {
            var n = 0f
            for (x in v) n += x * x
            n = sqrt(n)
            return if (n == 0f) v.copyOf() else FloatArray(v.size) { v[it] / n }
        }
    }
}
