package dev.outis.consent

import dev.outis.geom.Box
import org.junit.Assert.assertArrayEquals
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
    fun `una palma cerca de dos caras es ambigua y no cuenta para ninguna`() {
        val a = Box(100f, 200f, 60f, 60f)
        val b = Box(260f, 200f, 60f, 60f)
        assertArrayEquals(booleanArrayOf(false, false), ConsentGeometry.palmOwners(listOf(Palm(210f, 210f)), listOf(a, b)))
        assertArrayEquals(booleanArrayOf(true, false), ConsentGeometry.palmOwners(listOf(Palm(20f, 210f)), listOf(a, b)))
    }
}
