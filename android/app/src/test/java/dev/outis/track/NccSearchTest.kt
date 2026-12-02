package dev.outis.track

import dev.outis.geom.IntRect
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class NccSearchTest {

    @Test
    fun `la ventana es el doble de la plantilla y centrada en la prediccion`() {
        // Plantilla de 20×30 centrada en (100, 80): ventana de 40×60.
        assertEquals(IntRect(80, 50, 120, 110), nccSearchRect(100f, 80f, 20, 30, 2f, 320, 240))
    }

    @Test
    fun `se recorta a la imagen`() {
        assertEquals(IntRect(0, 0, 25, 35), nccSearchRect(5f, 5f, 20, 30, 2f, 320, 240))
        assertEquals(IntRect(295, 205, 320, 240), nccSearchRect(315f, 235f, 20, 30, 2f, 320, 240))
    }

    @Test
    fun `null si la plantilla ya no cabe dentro`() {
        assertNull(nccSearchRect(-15f, 100f, 20, 30, 2f, 320, 240))    // casi toda fuera por la izquierda
        assertNull(nccSearchRect(100f, 100f, 200, 30, 2f, 150, 240))   // más ancha que la imagen
    }
}
