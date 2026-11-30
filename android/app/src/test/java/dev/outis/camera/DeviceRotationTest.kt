package dev.outis.camera

import org.junit.Assert.assertEquals
import org.junit.Test

class DeviceRotationTest {

    private val hysteresis = 15
    private fun turn(orientation: Int, current: Int) = DeviceRotation.quarterTurn(orientation, current, hysteresis)

    @Test
    fun `cada orientacion va a su cuarto de vuelta`() {
        assertEquals(0, turn(0, 0))
        assertEquals(90, turn(90, 0))
        assertEquals(180, turn(180, 0))
        assertEquals(270, turn(270, 0))
        assertEquals(0, turn(359, 180))
        assertEquals(0, turn(5, 270))
    }

    @Test
    fun `con histeresis no cambia hasta pasar 45 mas el margen`() {
        assertEquals(0, turn(55, 0))      // 55 ≤ 45 + 15
        assertEquals(90, turn(65, 0))
        assertEquals(90, turn(35, 90))
        assertEquals(0, turn(25, 90))
        assertEquals(0, turn(300, 0))     // a 60° de 0: aún no
        assertEquals(270, turn(290, 0))
    }

    @Test
    fun `con el movil plano se queda como estaba`() {
        assertEquals(90, turn(-1, 90))
    }

    @Test
    fun `angularDistance da la vuelta por el 0`() {
        assertEquals(10, DeviceRotation.angularDistance(355, 5))
        assertEquals(180, DeviceRotation.angularDistance(0, 180))
        assertEquals(90, DeviceRotation.angularDistance(270, 0))
    }
}
