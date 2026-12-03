package dev.outis.consent

import dev.outis.geom.Box
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ConsentGeometryTest {

    /** Puntos de YuNet: ojo derecho, ojo izquierdo, nariz, comisura derecha, comisura izquierda (x, y). */
    private fun landmarks(rex: Float, rey: Float, lex: Float, ley: Float, nx: Float, ny: Float) =
        floatArrayOf(rex, rey, lex, ley, nx, ny, rex + 5, ny + 20, lex - 5, ny + 20)

    @Test
    fun `de frente`() {
        assertTrue(ConsentGeometry.isFrontal(landmarks(100f, 100f, 140f, 100f, 120f, 120f)))
        // Algo inclinada (10°), con la nariz en la mediatriz de los ojos: sigue de frente.
        assertTrue(ConsentGeometry.isFrontal(landmarks(100f, 100f, 139.4f, 106.9f, 116.5f, 123.8f)))
    }

    @Test
    fun `de perfil o muy inclinada no cuenta`() {
        assertFalse(ConsentGeometry.isFrontal(landmarks(100f, 100f, 140f, 100f, 136f, 120f)))   // nariz hacia un lado
        assertFalse(ConsentGeometry.isFrontal(landmarks(100f, 100f, 128f, 128f, 106f, 128f)))   // 45° de giro
        assertFalse(ConsentGeometry.isFrontal(null))                                            // sin puntos (Haar)
    }

    @Test
    fun `la palma cuenta a su lado o por encima, no lejos`() {
        val face = Box(200f, 200f, 60f, 60f)
        assertTrue(ConsentGeometry.inZone(Palm(300f, 220f), face))      // a la derecha, a la altura de la cara
        assertTrue(ConsentGeometry.inZone(Palm(230f, 130f), face))      // por encima
        assertFalse(ConsentGeometry.inZone(Palm(230f, 330f), face))     // muy por debajo (a la altura del pecho)
        assertFalse(ConsentGeometry.inZone(Palm(400f, 230f), face))     // demasiado lejos a un lado
    }

    @Test
    fun `una palma que tapa la cara no cuenta`() {
        val face = Box(200f, 200f, 60f, 60f)                            // centro (230, 230)
        assertFalse(ConsentGeometry.inZone(Palm(230f, 235f), face))     // en medio de la cara
        assertFalse(ConsentGeometry.inZone(Palm(262f, 230f), face))     // tapando media cara (centro en el borde)
        assertTrue(ConsentGeometry.inZone(Palm(285f, 230f), face))      // al lado, sin taparla
        assertArrayEquals(booleanArrayOf(false), ConsentGeometry.palmOwners(listOf(Palm(250f, 230f)), listOf(face)))
    }

    @Test
    fun `una palma sobre una cara no da el consentimiento a la de al lado`() {
        val a = Box(100f, 200f, 60f, 60f)
        val b = Box(240f, 200f, 60f, 60f)
        val overA = Palm(150f, 230f)
        assertTrue(ConsentGeometry.palmZone(b).let { overA.x >= it.x && overA.x <= it.right })   // cae en la zona de b…
        assertArrayEquals(booleanArrayOf(false, false), ConsentGeometry.palmOwners(listOf(overA), listOf(a, b)))   // …y no cuenta
    }

    @Test
    fun `donde cae la palma, para Depuracion`() {
        val a = Box(100f, 200f, 60f, 60f)
        val b = Box(260f, 200f, 60f, 60f)
        val faces = listOf(a, b)
        assertEquals(PalmPlace.BESIDE_ONE, ConsentGeometry.palmPlace(Palm(20f, 210f), faces))
        assertEquals(PalmPlace.OVER_FACE, ConsentGeometry.palmPlace(Palm(130f, 230f), faces))
        assertEquals(PalmPlace.AMBIGUOUS, ConsentGeometry.palmPlace(Palm(210f, 210f), faces))
        assertEquals(PalmPlace.AWAY, ConsentGeometry.palmPlace(Palm(600f, 600f), faces))
    }

    @Test
    fun `una palma cerca de dos caras es ambigua y no cuenta para ninguna`() {
        val a = Box(100f, 200f, 60f, 60f)
        val b = Box(260f, 200f, 60f, 60f)
        assertArrayEquals(booleanArrayOf(false, false), ConsentGeometry.palmOwners(listOf(Palm(210f, 210f)), listOf(a, b)))
        assertArrayEquals(booleanArrayOf(true, false), ConsentGeometry.palmOwners(listOf(Palm(20f, 210f)), listOf(a, b)))
    }
}
