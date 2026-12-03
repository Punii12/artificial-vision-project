package dev.outis.track

import dev.outis.geom.Box
import dev.outis.geom.Homography
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

// Secuencias sintéticas de detecciones. Parámetros propios (no los de Config) para que los tests
// no cambien al ajustar la app.
class TrackerTest {

    private val margin = 0.25f
    private val maxAge = 3
    private val nccMaxAge = 8
    private fun tracker() =
        Tracker(iouMin = 0.3f, maxAge = maxAge, nccMaxAge = nccMaxAge, anonMargin = margin, velocitySmoothing = 0.5f)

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

    // --- Tracker v2: relocalización por NCC (con un Relocalizer falso que "sabe" dónde está la cara) ---

    /** La cara en el fotograma k: se mueve a saltos irregulares, que la velocidad constante no predice. */
    private fun wander(k: Int) = face.copy(x = face.x + 7f * k, y = face.y + 4f * (k % 3))

    /** Dónde está la cara "de verdad" en el fotograma actual (lo que devuelve la NCC falsa). */
    private var currentTruth = face

    @Test
    fun `con NCC una cara que YuNet pierde sigue tapada donde la encuentra, mas alla de maxAge`() {
        val tr = tracker()
        tr.update(listOf(face))
        val id = tr.idOf(face)
        val ncc = Relocalizer { _, _ -> currentTruth }
        for (k in 1..nccMaxAge) {
            currentTruth = wander(k)
            val cover = tr.update(emptyList(), relocalizer = ncc)
            val track = tr.tracks.single()
            assertTrue("cara sin tapar en el fotograma $k", cover.covers(currentTruth))
            assertEquals(id, track.id)
            assertTrue(track.isRelocalized)
            assertEquals(k, track.misses)
            assertEquals(0, track.sinceMeasured)
        }
        // Aunque la NCC la siga encontrando, sin YuNet no dura más de nccMaxAge: podría ser el fondo.
        currentTruth = wander(nccMaxAge + 1)
        assertTrue(tr.update(emptyList(), relocalizer = ncc).isEmpty())
        assertTrue(tr.tracks.isEmpty())
    }

    @Test
    fun `si la NCC deja de encontrarla, se borra a los maxAge fotogramas como en el v1`() {
        val tr = tracker()
        tr.update(listOf(face))
        tr.update(emptyList()) { _, _ -> wander(1) }
        tr.update(emptyList()) { _, _ -> wander(2) }
        val lost = Relocalizer { _, _ -> null }
        repeat(maxAge) {
            assertEquals("aún se tapa", 1, tr.update(emptyList(), relocalizer = lost).size)
            assertFalse(tr.tracks.single().isRelocalized)
        }
        assertTrue(tr.update(emptyList(), relocalizer = lost).isEmpty())
    }

    @Test
    fun `la NCC no puede quedarse con la cara de otra persona que YuNet si ha detectado`() {
        val tr = tracker()
        val other = Box(400f, 300f, 60f, 60f)
        tr.update(listOf(face, other))
        val idFace = tr.idOf(face)
        val otherMoved = other.copy(x = other.x + 3f)
        // La NCC del track de `face` "encuentra" la cara de la otra persona: no vale.
        val cover = tr.update(listOf(otherMoved)) { _, _ -> otherMoved }
        val track = tr.tracks.single { it.id == idFace }
        assertFalse(track.isRelocalized)
        assertEquals(1, track.sinceMeasured)
        assertTrue("sigue tapada donde se la esperaba", cover.covers(face))
    }

    @Test
    fun `al volver a detectarla conserva el id y los contadores vuelven a cero`() {
        val tr = tracker()
        tr.update(listOf(face))
        val id = tr.idOf(face)
        for (k in 1..3) tr.update(emptyList()) { _, _ -> wander(k) }
        tr.update(listOf(wander(4)))
        val track = tr.tracks.single()
        assertEquals(id, track.id)
        assertEquals(0, track.misses)
        assertEquals(0, track.sinceMeasured)
    }

    // --- Tracker v3: movimiento de la cámara (homografía del fotograma anterior al actual) ---

    private fun pan(dx: Float, dy: Float) = Homography(doubleArrayOf(1.0, 0.0, dx.toDouble(), 0.0, 1.0, dy.toDouble(), 0.0, 0.0, 1.0))

    @Test
    fun `si la camara se mueve, la cara perdida se tapa donde la ha llevado la camara`() {
        // La cara está quieta en el mundo, pero la cámara gira y en la imagen todo se desplaza 12 px por
        // fotograma. Se detecta solo en el primero (velocidad 0), y luego YuNet la pierde.
        val tr = tracker()
        tr.update(listOf(face))
        for (k in 1..maxAge) {
            val truth = face.copy(x = face.x + 12f * k)
            val cover = tr.update(emptyList(), cameraMotion = pan(12f, 0f))
            assertTrue("cara sin tapar en el fotograma $k", cover.covers(truth))
        }
        // Sin la homografía (v1), con velocidad 0, la máscara se queda atrás: a los 2 fotogramas, la cara
        // ya se ha ido 24 px y el margen (0,25 × 60 = 15 px) no la cubre.
        val v1 = tracker()
        v1.update(listOf(face))
        v1.update(emptyList())
        val cover = v1.update(emptyList())
        assertEquals("el track del v1 sigue vivo", 1, cover.size)
        assertFalse(cover.covers(face.copy(x = face.x + 24f)))
    }

    @Test
    fun `con la camara compensada, la velocidad es solo la de la cara`() {
        // La cara se mueve 5 px por fotograma en el mundo y la cámara añade 8: en la imagen, 13 por fotograma.
        val tr = tracker()
        for (k in 0..12) tr.update(listOf(face.copy(x = face.x + 13f * k)), cameraMotion = if (k == 0) null else pan(8f, 0f))
        assertEquals(5f, tr.tracks.single().vx, 0.01f)
        // Y la predicción del siguiente fotograma junta las dos cosas: 8 de la cámara + 5 de la cara.
        val cover = tr.update(emptyList(), cameraMotion = pan(8f, 0f))
        val truth = face.copy(x = face.x + 13f * 13)
        assertTrue(cover.covers(truth))
        assertEquals(truth.x, tr.tracks.single().box.x, 0.1f)
    }

    @Test
    fun `la NCC busca alrededor de la posicion predicha`() {
        // 10 px por fotograma a la derecha: tras 6 detecciones, la predicción del siguiente va ~10 px más allá.
        val tr = tracker()
        for (k in 0..5) tr.update(listOf(face.copy(x = face.x + 10f * k)))
        var asked: Box? = null
        tr.update(emptyList()) { _, predicted -> asked = predicted; null }
        val expected = face.copy(x = face.x + 60f)
        assertEquals(expected.x, asked!!.x, 1f)
        assertEquals(expected.y, asked!!.y, 1e-3f)
    }

    @Test
    fun `una cara con consentimiento no se tapa, las demas si`() {
        val tr = tracker()
        val other = Box(400f, 100f, 60f, 60f)
        tr.update(listOf(face, other))
        val id = tr.idOf(face)
        assertEquals(listOf(other.expanded(margin)), tr.cover(setOf(id)))
        // Sin detección en este fotograma (perdida): con consentimiento, tampoco; sin él, sí.
        tr.update(listOf(other))
        assertEquals(listOf(other.expanded(margin)), tr.cover(setOf(id)))
        assertEquals(2, tr.cover(emptySet()).size)
    }
}
