package dev.outis.consent

import dev.outis.Config
import dev.outis.geom.Box

// Kotlin puro: se testea con JUnit en el PC.

/** Lo que FaceConsent necesita saber de un track de cara en este fotograma. */
data class FaceView(
    val id: Int,
    val box: Box,
    /** Detectado en el último fotograma clave y seguido sin perderse desde entonces (no a velocidad constante). */
    val confirmed: Boolean,
    /** De frente según los puntos de YuNet de su última detección; null si nunca los ha tenido (modo clásico). */
    val frontal: Boolean?,
    /**
     * Encontrado en este fotograma, por el detector o por el flujo óptico (no a velocidad constante), aunque YuNet
     * no lo haya visto en el último fotograma clave. Basta para que cuente la palma, no para destaparlo.
     */
    val tracked: Boolean = confirmed,
)

/** Por qué se destapa una cara. */
sealed interface Consent {
    /** La palma abierta junto a la cara durante PALM_HOLD_MS. */
    data object Gesture : Consent

    /** Reconocida como alguien de la lista blanca. */
    data class Whitelisted(val personId: Int) : Consent
}

/**
 * Estados ANON/VISIBLE de los tracks de cara (CLAUDE.md §5.4, ARCHITECTURE §2). Todo track empieza en ANON; pasa
 * a VISIBLE solo con una confirmación positiva, y vuelve a ANON ante cualquier duda (fail-closed):
 * - si deja de estar confirmado: YuNet no lo vio en el último fotograma clave, o va a velocidad constante;
 * - si su caja toca la de otra cara: el tracker podría haber saltado de una a otra;
 * - con la lista blanca, en cuanto un reconocimiento falla (o se borra a esa persona).
 * Al volver a ANON por las dos primeras, se pierde todo: el gesto y el historial de reconocimientos. Hay que
 * volver a dar el consentimiento o a ser reconocido.
 *
 * Una palma que se está sosteniendo (con la cara aún tapada) es más tolerante, porque con la mano tan cerca YuNet
 * a veces no ve la cara en un fotograma clave:
 * - si el flujo sigue encontrando la cara (`tracked`), la palma sigue contando, pero el gesto solo se da con la
 *   cara confirmada: si los 3 s se cumplen sin confirmar, se da al confirmarse (si la palma no ha faltado);
 * - si ni el flujo la encuentra, la palma no cuenta, pero lo que llevaba aguanta hasta `gapMs`, como cuando no se
 *   ve la palma.
 *
 * Gesto: la palma abierta junto a la cara (y solo de esa cara) durante PALM_HOLD_MS seguidos, con la cara de
 * frente. Va ligado al track: no se guarda nada.
 * Lista blanca: VISIBLE con ≥ WHITELIST_NEEDED de los últimos WHITELIST_HISTORY reconocimientos de la misma
 * persona, y el último también.
 *
 * Uso desde un solo hilo (el de análisis), una vez por fotograma, después del tracker.
 */
class FaceConsent(
    private val holdMs: Long = Config.PALM_HOLD_MS,
    private val gapMs: Long = Config.PALM_GAP_MS,
    private val history: Int = Config.WHITELIST_HISTORY,
    private val needed: Int = Config.WHITELIST_NEEDED,
) {
    private class State {
        var palmSinceMs = -1L
        var lastPalmMs = -1L
        var gesture = false
        var frontal: Boolean? = null
        val results = ArrayDeque<Int?>()     // id de la persona reconocida, o null si no lo fue
        var consent: Consent? = null
    }

    private val states = HashMap<Int, State>()

    /** Por qué se destapa el track `id` en este fotograma, o null si se tapa. */
    fun consent(id: Int): Consent? = states[id]?.consent

    /** Cuánto lleva la palma junto a la cara del track `id` (para el overlay), o null. */
    fun palmProgressMs(id: Int, nowMs: Long): Long? =
        states[id]?.takeIf { it.palmSinceMs >= 0 && !it.gesture }?.let { nowMs - it.palmSinceMs }

    /** Si el track `id` está de frente según su última detección con puntos (null si no se sabe). Para el overlay. */
    fun frontal(id: Int): Boolean? = states[id]?.frontal

    /** Reconocimientos recientes del track `id` que han dado `personId`, para el overlay. */
    fun recognitions(id: Int): List<Int?> = states[id]?.results?.toList().orEmpty()

    fun clear() = states.clear()

    /**
     * Un fotograma. `palms`: las palmas abiertas halladas en este fotograma, o null si no se han buscado.
     * `recognized`: los tracks reconocidos en este fotograma, con la persona (o null si no se parece a nadie).
     * `known`: si una persona sigue en la lista blanca. Devuelve los ids de los tracks que se destapan.
     */
    fun update(
        nowMs: Long,
        faces: List<FaceView>,
        palms: List<Palm>?,
        recognized: Map<Int, Int?>,
        known: (Int) -> Boolean,
    ): Set<Int> {
        states.keys.retainAll(faces.mapTo(HashSet()) { it.id })
        val owners = palms?.let { ConsentGeometry.palmOwners(it, faces.map { f -> f.box }) }
        val visible = HashSet<Int>()
        for ((i, face) in faces.withIndex()) {
            val st = states.getOrPut(face.id) { State() }
            if (face.frontal != null) st.frontal = face.frontal

            if (overlapsAnother(i, faces)) {
                // Fail-closed: pegada a otra cara, el tracker puede haber saltado de una persona a otra.
                states[face.id] = State().also { it.frontal = st.frontal }
                continue
            }
            if (!face.confirmed) {
                // Fail-closed: sin confirmar no sabemos del todo si sigue siendo la misma persona, así que se tapa y
                // pierde el consentimiento ya dado. Pero no la palma que estaba sosteniendo (ver arriba).
                val next = State().also {
                    it.frontal = st.frontal
                    if (!st.gesture && nowMs - st.lastPalmMs <= gapMs) {
                        it.palmSinceMs = st.palmSinceMs
                        it.lastPalmMs = st.lastPalmMs
                    }
                }
                states[face.id] = next
                if (face.tracked) countPalm(next, owners?.get(i), nowMs)
                continue
            }

            if (face.id in recognized) {
                st.results.addLast(recognized[face.id])
                while (st.results.size > history) st.results.removeFirst()
            }

            if (!st.gesture) {
                countPalm(st, owners?.get(i), nowMs)
                // La palma se ha visto durante `holdMs` sin faltar más de `gapMs`, y la cara está confirmada.
                if (st.palmSinceMs >= 0 && st.lastPalmMs - st.palmSinceMs >= holdMs) st.gesture = true
            }

            st.consent = when {
                st.gesture -> Consent.Gesture
                else -> whitelisted(st, known)
            }
            if (st.consent != null) visible += face.id
        }
        return visible
    }

    /**
     * La palma de este fotograma: `owned` = si hay una palma junto a esta cara (null si no se han buscado). Si hace
     * más de `gapMs` que no cuenta, se empieza de cero; antes de contar la de ahora, para que una palma que vuelve
     * tras mucho rato no herede lo de antes. Solo cuenta con la cara de frente.
     */
    private fun countPalm(st: State, owned: Boolean?, nowMs: Long) {
        if (st.palmSinceMs >= 0 && nowMs - st.lastPalmMs > gapMs) st.palmSinceMs = -1
        if (owned == true && st.frontal == true) {
            if (st.palmSinceMs < 0) st.palmSinceMs = nowMs
            st.lastPalmMs = nowMs
        }
    }

    private fun whitelisted(st: State, known: (Int) -> Boolean): Consent? {
        val last = st.results.lastOrNull() ?: return null
        if (!known(last)) return null
        return if (st.results.count { it == last } >= needed) Consent.Whitelisted(last) else null
    }

    private fun overlapsAnother(i: Int, faces: List<FaceView>): Boolean {
        val a = faces[i].box
        return faces.indices.any { j -> j != i && a.intersects(faces[j].box) }
    }

    private fun Box.intersects(o: Box) = x < o.right && o.x < right && y < o.bottom && o.y < bottom
}
