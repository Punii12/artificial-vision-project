package dev.outis.detect

import dev.outis.geom.Box
import org.junit.Assert.assertEquals
import org.junit.Test

// Los mismos casos están en lab/tests/test_nms.py: las dos implementaciones deben coincidir.
class NmsTest {

    private val a = Box(0f, 0f, 10f, 10f)
    private val b = Box(1f, 1f, 10f, 10f)      // IoU con a = 81 / 119 ≈ 0,68
    private val c = Box(20f, 20f, 10f, 10f)    // no toca a nadie
    private val d = Box(5f, 0f, 10f, 10f)      // IoU con a = 50 / 150 = 1/3

    @Test
    fun `nms quita la solapada de menos puntuacion`() {
        assertEquals(listOf(0, 2), nms(listOf(a, b, c), listOf(0.9f, 0.8f, 0.7f), 0.3f))
    }

    @Test
    fun `nms devuelve de mayor a menor puntuacion`() {
        assertEquals(listOf(2, 0), nms(listOf(c, b, a), listOf(0.7f, 0.8f, 0.9f), 0.3f))
    }

    @Test
    fun `nms el umbral es estricto`() {
        assertEquals(listOf(0), nms(listOf(a, d), listOf(0.9f, 0.8f), 0.3f))       // 1/3 > 0,3: se quita
        assertEquals(listOf(0, 1), nms(listOf(a, d), listOf(0.9f, 0.8f), 0.4f))    // 1/3 ≤ 0,4: se queda
    }

    @Test
    fun `nms con empate gana la primera`() {
        assertEquals(listOf(0), nms(listOf(b, a), listOf(0.5f, 0.5f), 0.3f))
    }

    @Test
    fun `nms sin cajas`() {
        assertEquals(emptyList<Int>(), nms(emptyList(), emptyList(), 0.3f))
    }
}
