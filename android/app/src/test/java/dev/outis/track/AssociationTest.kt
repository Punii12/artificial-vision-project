package dev.outis.track

import dev.outis.geom.Box
import org.junit.Assert.assertArrayEquals
import org.junit.Test

class AssociationTest {

    private val iouMin = 0.3f

    @Test
    fun `cada track se queda con su deteccion`() {
        val tracks = listOf(Box(0f, 0f, 10f, 10f), Box(100f, 0f, 10f, 10f))
        val dets = listOf(Box(101f, 1f, 10f, 10f), Box(1f, 1f, 10f, 10f))   // en otro orden
        assertArrayEquals(intArrayOf(1, 0), greedyIouMatch(tracks, dets, iouMin))
    }

    @Test
    fun `gana el IoU mas alto y una deteccion no va a dos tracks`() {
        val tracks = listOf(Box(0f, 0f, 10f, 10f), Box(4f, 0f, 10f, 10f))
        val dets = listOf(Box(5f, 0f, 10f, 10f))
        // IoU con el track 0: 50 / 150 = 0,33. Con el track 1: 90 / 110 = 0,82.
        assertArrayEquals(intArrayOf(-1, 0), greedyIouMatch(tracks, dets, iouMin))
    }

    @Test
    fun `por debajo del umbral no se asocia`() {
        // IoU = 20 / 180 = 0,11
        assertArrayEquals(intArrayOf(-1), greedyIouMatch(listOf(Box(0f, 0f, 10f, 10f)), listOf(Box(8f, 0f, 10f, 10f)), iouMin))
    }

    @Test
    fun `sin tracks o sin detecciones`() {
        assertArrayEquals(intArrayOf(), greedyIouMatch(emptyList(), listOf(Box(0f, 0f, 10f, 10f)), iouMin))
        assertArrayEquals(intArrayOf(-1), greedyIouMatch(listOf(Box(0f, 0f, 10f, 10f)), emptyList(), iouMin))
    }
}
