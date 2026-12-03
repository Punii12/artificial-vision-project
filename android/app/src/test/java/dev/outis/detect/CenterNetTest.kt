package dev.outis.detect

import org.junit.Assert.assertEquals
import org.junit.Test
import kotlin.math.ln

// El mismo caso está en lab/tests/test_centernet.py (test_caso_compartido_con_la_app).
class CenterNetTest {

    private val w = 6
    private val h = 4

    private fun maps(): Triple<FloatArray, FloatArray, FloatArray> {
        val heat = FloatArray(w * h)
        val size = FloatArray(2 * w * h)
        val offset = FloatArray(2 * w * h)
        fun set(a: FloatArray, channel: Int, y: Int, x: Int, v: Float) { a[channel * w * h + y * w + x] = v }
        heat[1 * w + 2] = 0.8f
        heat[2 * w + 4] = 0.7f
        set(size, 0, 1, 2, ln(4.0).toFloat()); set(size, 1, 1, 2, ln(1.0).toFloat())    // 32 × 8 px
        set(size, 0, 2, 4, ln(2.0).toFloat()); set(size, 1, 2, 4, ln(0.5).toFloat())    // 16 × 4 px
        set(offset, 0, 1, 2, 0.5f); set(offset, 1, 1, 2, 0.25f)
        set(offset, 0, 2, 4, 0.0f); set(offset, 1, 2, 4, 1.0f)
        return Triple(heat, size, offset)
    }

    private fun assertBox(x: Float, y: Float, bw: Float, bh: Float, d: Detection) {
        assertEquals(x, d.box.x, 1e-4f)
        assertEquals(y, d.box.y, 1e-4f)
        assertEquals(bw, d.box.w, 1e-4f)
        assertEquals(bh, d.box.h, 1e-4f)
    }

    @Test
    fun `caso compartido con lab`() {
        val (heat, size, offset) = maps()
        val out = decodeCenterNet(heat, size, offset, w, h, stride = 8, threshold = 0.5f, maxDetections = 50)
        assertEquals(2, out.size)
        assertBox(4f, 6f, 32f, 8f, out[0])
        assertEquals(0.8f, out[0].score, 1e-6f)
        assertBox(24f, 22f, 16f, 4f, out[1])
        assertEquals(0.7f, out[1].score, 1e-6f)
    }

    @Test
    fun `solo maximos locales por encima del umbral`() {
        val heat = FloatArray(w * h)
        heat[1 * w + 1] = 0.9f
        heat[1 * w + 2] = 0.6f      // al lado de un 0,9: no es máximo local
        heat[3 * w + 4] = 0.4f      // máximo local, pero bajo el umbral
        val zeros = FloatArray(2 * w * h)
        assertEquals(listOf(0.9f), decodeCenterNet(heat, zeros, zeros, w, h, 8, 0.5f, 50).map { it.score })
        assertEquals(2, decodeCenterNet(heat, zeros, zeros, w, h, 8, 0.3f, 50).size)
    }

    @Test
    fun `maxDetections se queda con las de mas puntuacion`() {
        val (heat, size, offset) = maps()
        val out = decodeCenterNet(heat, size, offset, w, h, 8, 0.5f, maxDetections = 1)
        assertEquals(listOf(0.8f), out.map { it.score })
    }
}
