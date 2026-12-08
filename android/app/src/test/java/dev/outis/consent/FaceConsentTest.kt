package dev.outis.consent

import dev.outis.geom.Box
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

// Parámetros propios (no los de Config) para que los tests no cambien al ajustar la app.
class FaceConsentTest {

    private val consent = FaceConsent(holdMs = 3000, gapMs = 600, history = 6, needed = 4)
    private val face = Box(200f, 200f, 60f, 60f)
    private val palm = Palm(300f, 220f)                 // a la derecha de la cara
    private val everyone: (Int) -> Boolean = { true }

    private fun view(id: Int = 1, box: Box = face, confirmed: Boolean = true, frontal: Boolean? = true, tracked: Boolean = confirmed) =
        FaceView(id, box, confirmed, frontal, tracked)

    /** Palma junto a la cara cada 100 ms, de `from` a `to` (ms). Devuelve lo visible al final. */
    private fun holdPalm(from: Long, to: Long, faces: List<FaceView> = listOf(view())): Set<Int> {
        var visible = emptySet<Int>()
        var t = from
        while (t <= to) {
            visible = consent.update(t, faces, listOf(palm), emptyMap(), everyone)
            t += 100
        }
        return visible
    }

    @Test
    fun `una cara nueva empieza tapada`() {
        assertTrue(consent.update(0, listOf(view()), null, emptyMap(), everyone).isEmpty())
        assertNull(consent.consent(1))
    }

    @Test
    fun `la palma 3 s junto a la cara la destapa, y no antes`() {
        assertTrue(holdPalm(0, 2900).isEmpty())
        assertEquals(setOf(1), holdPalm(3000, 3000))
        assertEquals(Consent.Gesture, consent.consent(1))
        // Ya destapada, sigue así sin la palma mientras siga confirmada y sola.
        assertEquals(setOf(1), consent.update(5000, listOf(view()), emptyList(), emptyMap(), everyone))
    }

    @Test
    fun `si la palma desaparece mas de un momento, se empieza de cero`() {
        holdPalm(0, 2000)
        consent.update(2700, listOf(view()), emptyList(), emptyMap(), everyone)    // 700 ms sin palma > 600
        assertTrue(holdPalm(2800, 5700).isEmpty())                                 // 2,9 s desde que volvió
        assertEquals(setOf(1), holdPalm(5800, 5800))
    }

    @Test
    fun `de perfil, la palma no cuenta`() {
        assertTrue(holdPalm(0, 4000, listOf(view(frontal = false))).isEmpty())
    }

    @Test
    fun `una palma entre dos caras no da consentimiento a ninguna`() {
        // La palma (300, 220) cae en la zona de las dos (sin que las caras se toquen).
        val left = view(1, Box(160f, 200f, 60f, 60f))
        val right = view(2, Box(350f, 200f, 60f, 60f))
        assertTrue(holdPalm(0, 4000, listOf(left, right)).isEmpty())
    }

    @Test
    fun `si deja de estar confirmada vuelve a taparse y pierde el gesto`() {
        holdPalm(0, 3000)
        assertTrue(consent.update(3100, listOf(view(confirmed = false)), null, emptyMap(), everyone).isEmpty())
        assertTrue(consent.update(3200, listOf(view()), null, emptyMap(), everyone).isEmpty())   // hay que repetirlo
    }

    @Test
    fun `un momento sin confirmar no pierde la palma que se esta sosteniendo`() {
        holdPalm(0, 1500)
        consent.update(1600, listOf(view(confirmed = false)), null, emptyMap(), everyone)
        assertTrue(consent.update(1700, listOf(view(confirmed = false)), listOf(palm), emptyMap(), everyone).isEmpty())
        assertTrue(holdPalm(1800, 2900).isEmpty())
        assertEquals(setOf(1), holdPalm(3000, 3000))           // 3 s desde el principio
    }

    @Test
    fun `si el flujo sigue la cara sin confirmar, la palma cuenta, pero el gesto espera a confirmarla`() {
        val followed = view(confirmed = false, tracked = true)
        assertTrue(holdPalm(0, 3500, listOf(followed)).isEmpty())   // 3,5 s de palma, sin confirmar: sigue tapada
        assertEquals(setOf(1), holdPalm(3600, 3600))                // al confirmarse, se destapa
    }

    @Test
    fun `con el gesto dado, sin confirmar se tapa aunque el flujo la siga`() {
        holdPalm(0, 3000)
        assertTrue(consent.update(3100, listOf(view(confirmed = false, tracked = true)), listOf(palm), emptyMap(), everyone).isEmpty())
        assertNull(consent.consent(1))
    }

    @Test
    fun `mucho rato sin confirmar, la palma empieza de cero`() {
        holdPalm(0, 2000)
        var t = 2100L
        while (t <= 2800) {                                    // 800 ms sin confirmar > 600
            consent.update(t, listOf(view(confirmed = false)), listOf(palm), emptyMap(), everyone)
            t += 100
        }
        assertTrue(holdPalm(2900, 5800).isEmpty())
        assertEquals(setOf(1), holdPalm(5900, 5900))           // 3 s desde que volvió a confirmarse
    }

    @Test
    fun `si toca a otra cara vuelve a taparse`() {
        holdPalm(0, 3000)
        val other = view(2, Box(250f, 210f, 60f, 60f))
        assertTrue(consent.update(3100, listOf(view(), other), null, emptyMap(), everyone).isEmpty())
        assertNull(consent.consent(1))
    }

    @Test
    fun `lista blanca, con 4 de los ultimos 6 de la misma persona`() {
        val results = listOf(7, 7, null, 7)
        var visible = emptySet<Int>()
        for ((k, r) in results.withIndex()) {
            visible = consent.update(k * 100L, listOf(view()), null, mapOf(1 to r), everyone)
            if (k < 3) assertTrue(visible.isEmpty())
        }
        assertTrue(visible.isEmpty())                                              // 3 de 4: aún no
        visible = consent.update(500, listOf(view()), null, mapOf(1 to 7), everyone)
        assertEquals(setOf(1), visible)                                            // 4 de 5
        assertEquals(Consent.Whitelisted(7), consent.consent(1))
        // Entre reconocimientos sigue destapada.
        assertEquals(setOf(1), consent.update(600, listOf(view()), null, emptyMap(), everyone))
    }

    @Test
    fun `en cuanto un reconocimiento falla, se tapa`() {
        for (k in 0 until 4) consent.update(k * 100L, listOf(view()), null, mapOf(1 to 7), everyone)
        assertEquals(setOf(1), consent.update(400, listOf(view()), null, emptyMap(), everyone))
        assertTrue(consent.update(500, listOf(view()), null, mapOf(1 to null), everyone).isEmpty())
        assertTrue(consent.update(600, listOf(view()), null, mapOf(1 to 8), everyone).isEmpty())   // otra persona
    }

    @Test
    fun `si se borra a la persona de la lista blanca, se tapa`() {
        for (k in 0 until 4) consent.update(k * 100L, listOf(view()), null, mapOf(1 to 7), everyone)
        assertTrue(consent.update(400, listOf(view()), null, emptyMap()) { it != 7 }.isEmpty())
    }

    @Test
    fun `el estado de un track que desaparece se olvida`() {
        holdPalm(0, 3000)
        consent.update(3100, emptyList(), null, emptyMap(), everyone)
        assertTrue(consent.update(3200, listOf(view()), null, emptyMap(), everyone).isEmpty())
    }
}
