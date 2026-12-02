package dev.outis.geom

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HomographyTest {

    // El mismo caso está en lab/tests/test_orb_homography.py (test_apply_homography_casos_compartidos_con_la_app).
    private val h = Homography(doubleArrayOf(1.02, -0.05, 6.0, 0.05, 1.02, -4.0, 1e-4, -2e-4, 1.0))

    private fun assertPoint(ex: Double, ey: Double, p: Pair<Double, Double>) {
        assertEquals(ex, p.first, 1e-9)
        assertEquals(ey, p.second, 1e-9)
    }

    @Test
    fun `map igual que en lab`() {
        assertPoint(105.5, 52.0, h.map(100.0, 50.0))
        assertPoint(6.0, -4.0, h.map(0.0, 0.0))
        assertPoint(325.60975609756093, 260.9756097560976, h.map(320.0, 240.0))
    }

    @Test
    fun `la identidad no mueve nada`() {
        assertPoint(37.0, -12.5, Homography.IDENTITY.map(37.0, -12.5))
        val b = Box(10f, 20f, 30f, 40f)
        assertEquals(b, Homography.IDENTITY.moveBox(b))
    }

    @Test
    fun `moveBox mueve el centro y conserva el tamano`() {
        val shift = Homography(doubleArrayOf(1.0, 0.0, 8.0, 0.0, 1.0, -3.0, 0.0, 0.0, 1.0))
        assertEquals(Box(18f, 17f, 30f, 40f), shift.moveBox(Box(10f, 20f, 30f, 40f)))
    }

    @Test
    fun `rescaled da lo mismo que reducir, aplicar H y volver a ampliar`() {
        val sx = 0.5
        val sy = 0.25
        val inFrame = h.rescaled(sx, sy)
        for ((x, y) in listOf(0.0 to 0.0, 100.0 to 50.0, 640.0 to 480.0)) {
            val (xs, ys) = h.map(x * sx, y * sy)
            assertPoint(xs / sx, ys / sy, inFrame.map(x, y))
        }
    }

    @Test
    fun `isPlausible descarta espejos, zooms grandes y mucha perspectiva`() {
        assertTrue(Homography.IDENTITY.isPlausible(0.3, 0.002))
        assertTrue(h.isPlausible(0.3, 0.002))
        assertFalse(Homography(doubleArrayOf(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)).isPlausible(0.3, 0.002))
        assertFalse(Homography(doubleArrayOf(2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0)).isPlausible(0.3, 0.002))
        assertFalse(Homography(doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.01, 0.0, 1.0)).isPlausible(0.3, 0.002))
        assertFalse(Homography(doubleArrayOf(1.0, 0.0, Double.NaN, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)).isPlausible(0.3, 0.002))
    }
}
