package dev.outis.geom

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

// Los mismos casos están en lab/tests/test_boxes.py: las dos implementaciones deben coincidir.
class GeometryTest {

    @Test
    fun `detectionSize reduce el lado largo y conserva la proporcion`() {
        assertEquals(IntSize(240, 320), Geometry.detectionSize(480, 640, 320))   // vertical
        assertEquals(IntSize(320, 240), Geometry.detectionSize(640, 480, 320))   // apaisado
        assertEquals(IntSize(320, 180), Geometry.detectionSize(1280, 720, 320))
    }

    @Test
    fun `detectionSize nunca amplia`() {
        assertEquals(IntSize(480, 640), Geometry.detectionSize(480, 640, 1000))
    }

    @Test
    fun `scaled lleva la caja de la imagen de deteccion al fotograma`() {
        assertEquals(Box(20f, 40f, 60f, 80f), Box(10f, 20f, 30f, 40f).scaled(2f, 2f))
    }

    @Test
    fun `expanded amplia cada lado una fraccion del tamano`() {
        assertEquals(Box(75f, 50f, 150f, 300f), Box(100f, 100f, 100f, 200f).expanded(0.25f))
    }

    @Test
    fun `iou de cajas iguales, disjuntas, que se tocan, solapadas y contenidas`() {
        val a = Box(0f, 0f, 10f, 10f)
        assertEquals(1f, a.iou(a), 1e-6f)
        assertEquals(0f, a.iou(Box(20f, 0f, 10f, 10f)), 1e-6f)
        assertEquals(0f, a.iou(Box(10f, 0f, 10f, 10f)), 1e-6f)      // solo comparten un borde
        assertEquals(1f / 3f, a.iou(Box(5f, 0f, 10f, 10f)), 1e-6f)  // 50 / (100 + 100 − 50)
        assertEquals(0.25f, a.iou(Box(0f, 0f, 5f, 5f)), 1e-6f)      // 25 / 100
        assertEquals(a.iou(Box(5f, 3f, 10f, 10f)), Box(5f, 3f, 10f, 10f).iou(a), 1e-6f)  // simétrico
    }

    @Test
    fun `toPixelRect redondea hacia fuera`() {
        assertEquals(IntRect(10, 20, 31, 41), Box(10.6f, 20.2f, 20.1f, 20.1f).toPixelRect(640, 480))
    }

    @Test
    fun `toPixelRect recorta a la imagen`() {
        assertEquals(IntRect(0, 0, 30, 40), Box(-10f, -5f, 40f, 45f).toPixelRect(640, 480))
        assertEquals(IntRect(600, 440, 640, 480), Box(600f, 440f, 100f, 100f).toPixelRect(640, 480))
    }

    @Test
    fun `toPixelRect devuelve null si la caja queda fuera`() {
        assertNull(Box(700f, 10f, 50f, 50f).toPixelRect(640, 480))
        assertNull(Box(-60f, 10f, 50f, 50f).toPixelRect(640, 480))
    }

    @Test
    fun `blockCounts da bloques cuadrados con N en el lado largo`() {
        assertEquals(IntSize(8, 8), Geometry.blockCounts(100, 100, 8, 1f))
        assertEquals(IntSize(4, 8), Geometry.blockCounts(50, 100, 8, 1f))
        assertEquals(IntSize(8, 5), Geometry.blockCounts(160, 100, 8, 1f))
    }

    @Test
    fun `blockCounts nunca da mas bloques que pixeles`() {
        assertEquals(IntSize(3, 2), Geometry.blockCounts(3, 2, 8, 1f))
        assertEquals(IntSize(1, 1), Geometry.blockCounts(1, 1, 8, 1f))
    }

    @Test
    fun `blockCounts con bloque minimo da menos bloques a las regiones pequenas`() {
        assertEquals(IntSize(8, 4), Geometry.blockCounts(200, 100, 8, 8f))   // bloques de 25 px: el mínimo no cambia nada
        assertEquals(IntSize(4, 4), Geometry.blockCounts(32, 32, 8, 8f))     // saldrían de 4 px → bloques de 8
        assertEquals(IntSize(5, 3), Geometry.blockCounts(40, 20, 8, 8f))     // 20 / 8 = 2,5 → 3
        assertEquals(IntSize(2, 2), Geometry.blockCounts(12, 12, 8, 8f))
        assertEquals(IntSize(1, 1), Geometry.blockCounts(4, 4, 8, 8f))       // más pequeña que un bloque
    }

    @Test
    fun `fitCenter encaja sin recortar y centra`() {
        // 480×640 (3:4) en una pantalla 1080×2000: ocupa el ancho y deja franjas arriba y abajo.
        assertEquals(IntRect(0, 280, 1080, 1720), Geometry.fitCenter(480, 640, 1080, 2000))
        // Imagen apaisada en pantalla vertical.
        assertEquals(IntRect(0, 595, 1080, 1405), Geometry.fitCenter(640, 480, 1080, 2000))
    }
}
