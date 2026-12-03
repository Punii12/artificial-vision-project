package dev.outis.detect

import dev.outis.geom.Box
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

// Los mismos casos están en lab/tests/test_nanodet.py.
class NanoDetTest {

    private val side = 416
    private val bins = NanoDet.REG_MAX + 1

    /** Por nivel: puntuaciones a 0 y distancias uniformes (esperanza 3,5 pasos). */
    private fun emptyLevels() = NanoDet.STRIDES.map { s ->
        val n = (side / s) * (side / s)
        NanoDet.Level(s, FloatArray(n * NanoDet.NUM_CLASSES), FloatArray(n * 4 * bins))
    }

    /** Logits de una distribución casi toda en `steps`, en la fila `i` y el lado `side4` de un nivel. */
    private fun setDistance(level: NanoDet.Level, i: Int, side4: Int, steps: Int) {
        val base = (i * 4 + side4) * bins
        for (k in 0 until bins) level.distances[base + k] = if (k == steps) 20f else -20f
    }

    private fun assertBox(x: Float, y: Float, w: Float, h: Float, b: Box, tol: Float = 1e-3f) {
        assertEquals(x, b.x, tol)
        assertEquals(y, b.y, tol)
        assertEquals(w, b.w, tol)
        assertEquals(h, b.h, tol)
    }

    @Test
    fun `letterbox de un fotograma apaisado y vertical`() {
        assertEquals(Letterbox(0.65f, 0, 52, 416, 312), NanoDet.letterbox(640, 480, side))
        val v = NanoDet.letterbox(480, 640, side)
        assertEquals(listOf(312, 416, 52, 0), listOf(v.width, v.height, v.left, v.top))
    }

    @Test
    fun `ida y vuelta del letterbox`() {
        val lb = NanoDet.letterbox(640, 480, side)
        val box = Box(100f, 80f, 200f, 120f)
        val inNet = Box(box.x * lb.scale + lb.left, box.y * lb.scale + lb.top, box.w * lb.scale, box.h * lb.scale)
        assertBox(100f, 80f, 200f, 120f, NanoDet.unletterbox(inNet, lb, 640, 480))
        // Lo que se sale por las bandas se recorta.
        assertBox(0f, 0f, 40f / 0.65f, 8f / 0.65f, NanoDet.unletterbox(Box(-10f, 0f, 50f, 60f), lb, 640, 480))
    }

    @Test
    fun `rejilla en orden de filas`() {
        assertEquals(Pair(3.5f, 3.5f), NanoDet.anchor(side, 8, 0))
        assertEquals(Pair(11.5f, 3.5f), NanoDet.anchor(side, 8, 1))
        assertEquals(Pair(3.5f, 11.5f), NanoDet.anchor(side, 8, 52))
        assertEquals(Pair(15.5f, 15.5f), NanoDet.anchor(side, 32, 0))
    }

    @Test
    fun `solo cuentan las clases de vehiculo`() {
        val levels = emptyLevels()
        levels[0].scores[100 * NanoDet.NUM_CLASSES + 0] = 0.99f            // persona
        assertTrue(NanoDet.decode(levels, side, NanoDet.VEHICLE_CLASSES, 0.2f).isEmpty())
        levels[0].scores[100 * NanoDet.NUM_CLASSES + 7] = 0.4f             // camión
        val out = NanoDet.decode(levels, side, NanoDet.VEHICLE_CLASSES, 0.2f)
        assertEquals(1, out.size)
        assertEquals(7, out[0].cls)
        assertEquals(0.4f, out[0].score, 1e-6f)
    }

    @Test
    fun `caso compartido con lab`() {
        val levels = emptyLevels()
        // Paso 8, fila 2, columna 3 → punto (27,5; 19,5); coche con 0,9; distancias 1, 2, 3 y 4 pasos.
        val i = 2 * 52 + 3
        levels[0].scores[i * NanoDet.NUM_CLASSES + 2] = 0.9f
        for ((side4, steps) in listOf(1, 2, 3, 4).withIndex()) setDistance(levels[0], i, side4, steps)
        // Paso 32, fila 1, columna 0 → punto (15,5; 47,5); moto con 0,5; distancias uniformes (3,5 pasos = 112 px).
        levels[2].scores[13 * NanoDet.NUM_CLASSES + 3] = 0.5f
        val out = NanoDet.decode(levels, side, NanoDet.VEHICLE_CLASSES, 0.3f)
        assertEquals(2, out.size)
        assertBox(27.5f - 8, 19.5f - 16, 8f + 24, 16f + 32, out[0].box)
        assertEquals(0.9f, out[0].score, 1e-6f)
        assertEquals(2, out[0].cls)
        assertBox(15.5f - 112, 47.5f - 112, 224f, 224f, out[1].box)
        assertEquals(0.5f, out[1].score, 1e-6f)
        assertEquals(3, out[1].cls)
    }
}
