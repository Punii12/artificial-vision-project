package dev.outis.detect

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

    private fun det(x: Float, y: Float, w: Float, h: Float, s: Float) = Detection(Box(x, y, w, h), s, null)

    @Test
    fun `combinar caso compartido con lab`() {
        val cars = listOf(Vehicle(car, 0.8f), Vehicle(Box(450f, 300f, 80f, 60f), 0.25f))
        val inCar = listOf(det(150f, 250f, 40f, 10f, 0.6f), det(10f, 10f, 40f, 10f, 0.9f))
        val anywhere = listOf(det(152f, 251f, 40f, 10f, 0.7f), det(560f, 20f, 50f, 12f, 0.55f), det(300f, 20f, 50f, 12f, 0.45f))
        assertEquals(listOf(0.7f, 0.55f), PlateSearch.combine(cars, inCar, anywhere).map { it.score })
    }

    @Test
    fun `una sola red caso compartido con lab`() {
        val plates = listOf(
            det(150f, 250f, 40f, 10f, 0.45f),     // dentro del coche y ≥ 0,4: vale
            det(152f, 251f, 40f, 10f, 0.42f),     // la misma, algo desplazada: se junta con la anterior
            det(10f, 10f, 40f, 10f, 0.45f),       // fuera de todo vehículo y < 0,5: no vale
            det(560f, 20f, 50f, 12f, 0.55f),      // fuera, pero ≥ 0,5: vale
            det(200f, 200f, 40f, 10f, 0.35f),     // dentro, pero < 0,4: no vale
        )
        assertEquals(listOf(0.55f, 0.45f), PlateSearch.combineSingle(listOf(Vehicle(car, 0.6f)), plates).map { it.score })
    }

    @Test
    fun `sin matriculas no se tapa nada del vehiculo`() =
        assertTrue(PlateSearch.combineSingle(listOf(Vehicle(car, 0.9f)), emptyList()).isEmpty())

    @Test
    fun `fraccion dentro`() {
        assertEquals(1f, PlateSearch.insideFraction(Box(150f, 250f, 40f, 10f), car), 1e-6f)
        assertEquals(0.5f, PlateSearch.insideFraction(Box(380f, 150f, 40f, 10f), car), 1e-6f)
        assertEquals(0f, PlateSearch.insideFraction(Box(500f, 150f, 40f, 10f), car), 1e-6f)
    }

    @Test
    fun `recortes solo de vehiculos estrechos caso compartido con lab`() {
        val cars = listOf(Vehicle(car, 0.9f), Vehicle(Box(400f, 200f, 100f, 60f), 0.6f))
        assertEquals(listOf(Pair(IntRect(380, 188, 520, 272), IntSize(210, 126))), PlateSearch.smallVehicleCrops(cars, 640, 480))
    }

    @Test
    fun `escala y vuelta del recorte`() {
        assertEquals(1.5f, PlateSearch.cropScale(200, 100), 1e-6f)
        assertEquals(384f / 600, PlateSearch.cropScale(600, 300), 1e-6f)
        assertNull(PlateSearch.cropSize(IntRect(0, 0, 200, 10), 1.5f))
        val b = PlateSearch.fromCrop(Box(150f, 300f, 60f, 15f), IntRect(70, 80, 430, 320), IntSize(540, 360))
        assertEquals(Box(170f, 280f, 40f, 10f), b)
    }

    @Test
    fun `una red con recortes y la caja ampliada caso compartido con lab`() {
        val cars = listOf(Vehicle(Box(400f, 200f, 100f, 60f), 0.6f))
        val plates = listOf(det(395f, 240f, 20f, 6f, 0.42f))       // se sale 5 px: dentro con la caja ampliada
        val crops = listOf(det(430f, 245f, 24f, 6f, 0.47f), det(460f, 210f, 24f, 6f, 0.43f))
        assertEquals(listOf(0.47f, 0.42f), PlateSearch.combineSingle(cars, plates, crops).map { it.score })
        assertTrue(PlateSearch.combine(cars, plates, emptyList(), 0f).isEmpty())
    }
}
