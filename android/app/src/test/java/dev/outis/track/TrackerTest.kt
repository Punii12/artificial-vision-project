package dev.outis.track

import dev.outis.geom.Box
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

// Secuencias sintéticas de detecciones. Parámetros propios (no los de Config) para que los tests
// no cambien al ajustar la app.
class TrackerTest {

    private val margin = 0.25f
    private val growth = 0.1f
    private val maxAge = 3
    private fun tracker() = Tracker(iouMin = 0.3f, maxAge = maxAge, anonMargin = margin, marginGrowth = growth)

    private val face = Box(100f, 100f, 60f, 60f)

    private fun Box.covers(inner: Box) =
        x <= inner.x && y <= inner.y && right >= inner.right && bottom >= inner.bottom

    private fun List<Box>.covers(inner: Box) = any { it.covers(inner) }

    private fun Tracker.idOf(box: Box) = tracks.single { it.box == box }.id

    @Test
    fun `una deteccion nueva se tapa en su mismo fotograma`() {
        val tr = tracker()
        assertEquals(listOf(face.expanded(margin)), tr.update(listOf(face)))
        assertEquals(1, tr.tracks.size)
        assertFalse(tr.tracks.single().isLost)
    }

    @Test
    fun `si la deteccion desaparece k fotogramas la cara sigue tapada con margen creciente`() {
        val tr = tracker()
        tr.update(listOf(face))
        val id = tr.idOf(face)
        var previous = face.expanded(margin)
        for (k in 1..maxAge) {
            val box = tr.update(emptyList()).single()
            assertEquals(face.expanded(margin + growth * k), box)
            assertTrue("el margen crece en cada fotograma", box.covers(previous) && box.w > previous.w)
            assertEquals(k, tr.tracks.single().misses)
            assertEquals(id, tr.tracks.single().id)
            previous = box
        }
    }

    @Test
    fun `al volver a detectarse conserva el id y vuelve al margen normal`() {
        val tr = tracker()
        tr.update(listOf(face))
        val id = tr.idOf(face)
        repeat(2) { tr.update(emptyList()) }
        val moved = Box(106f, 103f, 60f, 60f)
        assertEquals(listOf(moved.expanded(margin)), tr.update(listOf(moved)))
        assertEquals(id, tr.idOf(moved))
        assertEquals(0, tr.tracks.single().misses)
    }

    @Test
    fun `pasado MAX_AGE el track se borra`() {
        val tr = tracker()
        tr.update(listOf(face))
        repeat(maxAge) { tr.update(emptyList()) }
        assertEquals("con misses = MAX_AGE aún se tapa", 1, tr.tracks.size)
        assertTrue(tr.update(emptyList()).isEmpty())
        assertTrue(tr.tracks.isEmpty())
    }

    @Test
    fun `una deteccion lejos de todo track abre uno nuevo y el viejo sigue tapado`() {
        val tr = tracker()
        tr.update(listOf(face))
        val far = Box(400f, 300f, 60f, 60f)
        val cover = tr.update(listOf(far))
        assertEquals(2, tr.tracks.size)
        assertTrue(cover.covers(far))
        assertTrue(cover.covers(face))
        assertTrue(tr.tracks.single { it.box == face }.isLost)
    }

    @Test
    fun `dos caras que se cruzan conservan su id y estan tapadas en todos los fotogramas`() {
        // A va a la derecha y B a la izquierda, 5 px por fotograma y separadas 40 px en vertical: se solapan
        // al cruzarse, pero cada detección se parece más a su propio track que al de la otra.
        // Justo antes del cruce, B queda oculta detrás de A dos fotogramas (YuNet no la ve).
        val tr = tracker()
        val hidden = 18..19
        var idA = 0
        var idB = 0
        for (f in 0..40) {
            val a = Box(100f + 5 * f, 100f, 60f, 60f)
            val b = Box(300f - 5 * f, 140f, 60f, 60f)
            val cover = tr.update(if (f in hidden) listOf(a) else listOf(a, b))

            assertTrue("A sin tapar en el fotograma $f", cover.covers(a))
            assertTrue("B sin tapar en el fotograma $f", cover.covers(b))   // también mientras no se detecta
            assertEquals(2, tr.tracks.size)
            if (f == 0) {
                idA = tr.idOf(a)
                idB = tr.idOf(b)
            } else {
                assertEquals(idA, tr.idOf(a))
                if (f !in hidden) assertEquals(idB, tr.idOf(b))
            }
        }
    }
}
