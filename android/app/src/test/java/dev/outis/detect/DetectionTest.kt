package dev.outis.detect

import dev.outis.geom.Box
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Test

class DetectionTest {

    @Test
    fun `caja y puntos pasan de la imagen de deteccion al fotograma`() {
        // Detección a 320×240, fotograma de 640×480: todo ×2. Los puntos alternan x e y.
        val d = Detection(Box(10f, 20f, 30f, 40f), 0.9f, floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f, 10f))
        val f = d.scaled(2f, 3f)
        assertEquals(Box(20f, 60f, 60f, 120f), f.box)
        assertArrayEquals(floatArrayOf(2f, 6f, 6f, 12f, 10f, 18f, 14f, 24f, 18f, 30f), f.landmarks, 1e-6f)
        assertEquals(0.9f, f.score, 0f)
    }

    @Test
    fun `sin puntos, y sin escala no cambia`() {
        assertNull(Detection(Box(1f, 1f, 1f, 1f), 0.5f, null).scaled(2f, 2f).landmarks)
        val d = Detection(Box(1f, 1f, 1f, 1f), 0.5f, null)
        assertSame(d, d.scaled(1f, 1f))
    }
}
