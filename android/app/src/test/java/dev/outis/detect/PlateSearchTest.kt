package dev.outis.detect

import dev.outis.Config
import dev.outis.geom.Box
import dev.outis.geom.IntRect
import dev.outis.geom.IntSize
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

// Los mismos casos están en lab/tests/test_plate_search.py.
class PlateSearchTest {

    private val car = Box(100f, 100f, 300f, 200f)        // cercano: 300 px de ancho

    private fun assertBox(x: Float, y: Float, w: Float, h: Float, b: Box) {
        assertEquals(x, b.x, 1e-3f)
        assertEquals(y, b.y, 1e-3f)
        assertEquals(w, b.w, 1e-3f)
        assertEquals(h, b.h, 1e-3f)
    }

    private fun det(x: Float, y: Float, w: Float, h: Float, s: Float) = Detection(Box(x, y, w, h), s, null)

    @Test
    fun `recorte del vehiculo con margen y dentro de la imagen`() {
        assertEquals(IntRect(70, 80, 430, 320), PlateSearch.carCrop(car, 640, 480))
        assertEquals(IntRect(590, 390, 640, 480), PlateSearch.carCrop(Box(600f, 400f, 100f, 100f), 640, 480))
        assertNull(PlateSearch.carCrop(Box(700f, 10f, 50f, 50f), 640, 480))
    }

    @Test
    fun `escala del recorte`() {
        assertEquals(1.5f, PlateSearch.cropScale(200, 100), 1e-6f)
        assertEquals(384f / 600, PlateSearch.cropScale(600, 300), 1e-6f)        // sin pasar de 384
        assertEquals(IntSize(300, 150), PlateSearch.cropSize(IntRect(0, 0, 200, 100), 1.5f))
        assertNull(PlateSearch.cropSize(IntRect(0, 0, 200, 10), 1.5f))          // < 16 px
    }

    @Test
    fun `de vuelta al fotograma`() {
        val b = PlateSearch.fromCrop(Box(150f, 300f, 60f, 15f), IntRect(70, 80, 430, 320), IntSize(540, 360))
        assertBox(170f, 280f, 40f, 10f, b)
    }

    @Test
    fun `zona probable`() = assertBox(115f, 170f, 270f, 124f, PlateSearch.plateZone(car))

    @Test
    fun `combinar caso compartido con lab`() {
        val cars = listOf(Vehicle(car, 0.8f, 2), Vehicle(Box(450f, 300f, 80f, 60f), 0.25f, 2))
        val crops = listOf(det(150f, 250f, 40f, 10f, 0.6f), det(10f, 10f, 40f, 10f, 0.9f))
        val full = listOf(det(152f, 251f, 40f, 10f, 0.7f), det(560f, 20f, 50f, 12f, 0.55f), det(300f, 20f, 50f, 12f, 0.45f))
        val hits = PlateSearch.combine(cars, crops, full)
        assertEquals(listOf(0.7f, 0.55f), hits.map { it.score })
        assertTrue(hits.all { it.kind == PlateKind.PLATE })
        // Sin la matrícula del cercano, se tapa su zona; el lejano (80 px, 0,25) no lleva zona.
        val onlyFar = PlateSearch.combine(cars, emptyList(), listOf(det(560f, 20f, 50f, 12f, 0.55f)))
        val zones = onlyFar.filter { it.kind == PlateKind.ZONE }
        assertEquals(1, zones.size)
        assertBox(115f, 170f, 270f, 124f, zones[0].box)
    }

    @Test
    fun `la zona solo en vehiculos seguros y cercanos`() {
        val doubtful = listOf(Vehicle(car, Config.CAR_ZONE_THRESHOLD - 0.01f, 2))
        val farAway = listOf(Vehicle(Box(0f, 0f, Config.CAR_ZONE_MIN_WIDTH - 1f, 100f), 0.9f, 2))
        assertTrue(PlateSearch.combine(doubtful, emptyList(), emptyList()).isEmpty())
        assertTrue(PlateSearch.combine(farAway, emptyList(), emptyList()).isEmpty())
    }
}
