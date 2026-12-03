package dev.outis.consent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SessionGalleryTest {

    /** Firmas de juguete: 4 dimensiones, casi ortogonales entre personas. */
    private val ana = floatArrayOf(1f, 0.1f, 0f, 0f)
    private val anaOtraVez = floatArrayOf(0.9f, 0.2f, 0.05f, 0f)
    private val bea = floatArrayOf(0f, 1f, 0.1f, 0f)
    private val desconocido = floatArrayOf(0f, 0f, 0f, 1f)

    private fun gallery(maxPeople: Int = 20) =
        SessionGallery(samples = 3, spacingMs = 300, maxPeople = maxPeople, threshold = 0.5f)

    @Test
    fun `quien hace el gesto queda recordado con un id negativo`() {
        val g = gallery()
        assertTrue(g.add(trackId = 1, embedding = ana, nowMs = 0))
        val m = g.best(anaOtraVez)
        assertTrue(m != null && SessionGallery.isSessionId(m.personId) && g.contains(m.personId))
        assertNull(g.best(desconocido))
        assertNull(gallery().best(ana))                                   // vacía: nadie
    }

    @Test
    fun `las firmas van espaciadas y hasta un maximo`() {
        val g = gallery()
        g.add(1, ana, 0)
        assertFalse(g.wants(1, 100))                    // < 300 ms
        assertFalse(g.add(1, anaOtraVez, 100))
        assertTrue(g.wants(1, 300))
        assertTrue(g.add(1, anaOtraVez, 300))
        assertTrue(g.add(1, ana, 600))                  // 3 firmas: ya no hacen falta más
        assertFalse(g.wants(1, 900))
        assertFalse(g.add(1, ana, 900))
        assertTrue(g.wants(2, 0))                       // otro track con el gesto: sí
    }

    @Test
    fun `si el track salta a otra cara, su firma no se guarda`() {
        val g = gallery()
        g.add(1, ana, 0)
        assertFalse(g.add(1, bea, 300))
        assertNull(g.best(bea))
        assertEquals(1, g.size)
    }

    @Test
    fun `al volver con otro track es la misma persona, y un gesto nuevo crea otra`() {
        val g = gallery()
        g.add(1, ana, 0)
        val id = g.best(ana)!!.personId
        g.retainTracks(emptySet())                      // el track 1 muere: la persona sigue
        assertEquals(id, g.best(anaOtraVez)?.personId)
        g.add(2, ana, 1000)                             // nuevo gesto, nuevo track: otra entrada
        assertEquals(2, g.size)
    }

    @Test
    fun `con el maximo de personas se olvida a la mas antigua`() {
        val g = gallery(maxPeople = 2)
        g.add(1, ana, 0)
        val anaId = g.best(ana)!!.personId
        g.add(2, bea, 0)
        g.add(3, desconocido, 0)
        assertEquals(2, g.size)
        assertFalse(g.contains(anaId))
        assertNull(g.best(ana))
        assertTrue(g.wants(1, 1000))                    // el track 1 ya no apunta a nadie
    }

    @Test
    fun `olvidar lo borra todo y los ids no se reutilizan`() {
        val g = gallery()
        g.add(1, ana, 0)
        val viejo = g.best(ana)!!.personId
        g.clear()
        assertTrue(g.isEmpty)
        assertNull(g.best(ana))
        g.add(1, ana, 0)
        val nuevo = g.best(ana)!!.personId
        assertTrue(nuevo != viejo)
        assertFalse(g.contains(viejo))
    }
}
