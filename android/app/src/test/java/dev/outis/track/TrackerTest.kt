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
    private val maxAge = 3
    private fun tracker() = Tracker(iouMin = 0.3f, maxAge = maxAge, anonMargin = margin, velocitySmoothing = 0.5f)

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
    fun `una cara quieta que deja de detectarse sigue tapada en su sitio y sin crecer`() {
        val tr = tracker()
        tr.update(listOf(face))
        val id = tr.idOf(face)
        for (k in 1..maxAge) {
            assertEquals(listOf(face.expanded(margin)), tr.update(emptyList()))
            assertEquals(k, tr.tracks.single().misses)
            assertEquals(id, tr.tracks.single().id)
        }
    }

    @Test
    fun `una cara en movimiento que deja de detectarse se tapa donde predice su velocidad`() {
        // 12 px por fotograma hacia la derecha. Sin predicción, tras 3 fotogramas perdida la cara estaría
        // 36 px más allá de su última caja, más de lo que cubre el margen (0,25 × 60 = 15 px).
        // Se pierde dos veces: la segunda comprueba que la velocidad medida a través del primer hueco
        // (3 fotogramas entre detecciones) sigue siendo la buena.
        val tr = tracker()
        val hidden = (10..11) + (16..18)
        val size = face.expanded(margin)
        var id = 0
        for (f in 0..18) {
            val truth = face.copy(x = face.x + 12f * f)
            val cover = tr.update(if (f in hidden) emptyList() else listOf(truth))

            val box = cover.single()
            assertTrue("cara sin tapar en el fotograma $f", box.covers(truth))
            assertEquals("el recuadro no crece (fotograma $f)", size.w, box.w, 1e-3f)
            assertEquals(size.h, box.h, 1e-3f)
            if (f in hidden) {
                assertEquals("la predicción se desvía en el fotograma $f", truth.x, tr.tracks.single().box.x, 1f)
            }
            if (f == 0) id = tr.tracks.single().id else assertEquals(id, tr.tracks.single().id)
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
