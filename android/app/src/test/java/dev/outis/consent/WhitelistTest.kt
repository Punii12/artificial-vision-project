package dev.outis.consent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.IOException

class WhitelistTest {

    /** Firmas de juguete: 4 dimensiones, casi ortogonales entre personas. */
    private val ana = floatArrayOf(1f, 0.1f, 0f, 0f)
    private val bea = floatArrayOf(0f, 1f, 0.1f, 0f)
    private val anaOtraVez = floatArrayOf(0.9f, 0.2f, 0.05f, 0f)
    private val desconocido = floatArrayOf(0f, 0f, 0f, 1f)

    @Test
    fun `reconoce a la persona mas parecida si pasa el umbral`() {
        val list = Whitelist().add("Ana", listOf(ana), 1L).add("Bea", listOf(bea), 2L)
        val ids = list.people.map { it.id }
        assertEquals(ids[0], list.best(anaOtraVez, threshold = 0.5f)?.personId)
        assertNull(list.best(desconocido, threshold = 0.5f))
        assertNull(Whitelist().best(ana, threshold = 0.5f))                      // lista vacía: nadie
    }

    @Test
    fun `cuenta la firma mas parecida de cada persona`() {
        val list = Whitelist().add("Ana", listOf(desconocido, ana), 1L)
        val m = list.best(anaOtraVez, threshold = 0.5f)
        assertTrue(m != null && m.similarity > 0.9f)
    }

    @Test
    fun `borrar a alguien quita sus firmas y no reutiliza su id`() {
        val list = Whitelist().add("Ana", listOf(ana), 1L)
        val id = list.people.single().id
        val sin = list.remove(id)
        assertTrue(sin.isEmpty)
        assertFalse(sin.contains(id))
        assertNull(sin.best(ana, threshold = 0.5f))
        assertTrue(sin.add("Bea", listOf(bea), 2L).people.single().id != id)
    }

    @Test
    fun `se guarda y se lee igual`() {
        val list = Whitelist().add("Ana María", listOf(ana, anaOtraVez), 123L).add("Bea", listOf(bea), 456L)
        val bytes = ByteArrayOutputStream().also { list.write(it) }.toByteArray()
        val back = Whitelist.read(ByteArrayInputStream(bytes))
        assertEquals(list.people.map { it.id to it.name }, back.people.map { it.id to it.name })
        assertEquals(listOf(123L, 456L), back.people.map { it.createdMs })
        assertEquals(list.best(anaOtraVez, 0.5f), back.best(anaOtraVez, 0.5f))
        // El siguiente id también se conserva: un alta nueva no reutiliza el de nadie.
        assertEquals(list.add("C", listOf(desconocido), 1L).people.last().id, back.add("C", listOf(desconocido), 1L).people.last().id)
    }

    @Test(expected = IOException::class)
    fun `un fichero que no es una lista blanca no se lee`() {
        Whitelist.read(ByteArrayInputStream("no soy una lista".toByteArray()))
    }

    @Test
    fun `coseno`() {
        assertEquals(1f, Whitelist.cosine(ana, floatArrayOf(2f, 0.2f, 0f, 0f)), 1e-5f)
        assertEquals(0f, Whitelist.cosine(ana, desconocido), 1e-5f)
    }
}
