package dev.outis.track

import dev.outis.geom.Box
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

// Tracker + FaceFlow con flujos falsos. Parámetros propios (no los de Config) para que los tests no cambien al
// ajustar la app.
class FaceFlowTest {

    private val margin = 0.25f
    private val maxAge = 3
    private val maxMisses = 6
    private val face = Box(100f, 100f, 60f, 60f)

    private val tracker = Tracker(iouMin = 0.3f, maxAge = maxAge, nccMaxAge = 24, anonMargin = margin, velocitySmoothing = 0.5f)
    private val flow = FaceFlow(maxPoints = 20, reseedBelow = 8, minPoints = 3, maxScaleStep = 1.15f)

    /** Esquinas falsas: una rejilla de 3×3 dentro de la caja. */
    private val grid = CornerFinder { box, max ->
        val pts = ArrayList<Float>()
        for (gy in 1..3) for (gx in 1..3) {
            pts += box.x + box.w * gx / 4
            pts += box.y + box.h * gy / 4
        }
        pts.take(2 * max).toFloatArray()
    }

    private fun translation(dx: Float, dy: Float = 0f) =
        PointFlow { p -> FloatArray(p.size) { if (it % 2 == 0) p[it] + dx else p[it] + dy } }

    private val lost = PointFlow { p -> FloatArray(p.size) { Float.NaN } }

    /** Un fotograma, como en el Pipeline. */
    private fun frame(detections: List<Box>, pointFlow: PointFlow?): List<Box> {
        flow.begin(pointFlow)
        return tracker.update(detections, null, maxMisses, flow).also { flow.end(tracker.tracks, grid) }
    }

    private fun assertBox(expected: Box, actual: Box) {
        assertEquals(expected.x, actual.x, 1e-3f)
        assertEquals(expected.y, actual.y, 1e-3f)
        assertEquals(expected.w, actual.w, 1e-3f)
        assertEquals(expected.h, actual.h, 1e-3f)
    }

    @Test
    fun `entre detecciones la cara sigue a sus puntos`() {
        frame(listOf(face), null)
        for (k in 1..2) {
            val cover = frame(emptyList(), translation(10f, -4f))
            val moved = face.copy(x = face.x + 10f * k, y = face.y - 4f * k)
            assertBox(moved, tracker.tracks.single().box)
            assertEquals(listOf(moved.expanded(margin)).size, cover.size)
            assertBox(moved.expanded(margin), cover.single())
            assertTrue(tracker.tracks.single().isRelocalized)
            assertFalse(flow.failed)
        }
    }

    @Test
    fun `si el flujo falla, pide detectar y la cara sigue a velocidad constante`() {
        frame(listOf(face), null)
        frame(listOf(face.copy(x = face.x + 12f)), translation(12f))          // velocidad: 12 px por fotograma…
        frame(listOf(face.copy(x = face.x + 24f)), translation(12f))
        frame(emptyList(), lost)                                              // …y el flujo falla
        assertTrue(flow.failed)
        val t = tracker.tracks.single()
        assertEquals(1, t.sinceMeasured)
        assertTrue(t.box.x > face.x + 24f)                                    // sigue avanzando, no se queda atrás
    }

    @Test
    fun `sin fotograma anterior no hay flujo y pide detectar`() {
        frame(listOf(face), null)
        frame(emptyList(), null)
        assertTrue(flow.failed)
        assertEquals(1, tracker.tracks.single().sinceMeasured)
    }

    @Test
    fun `una cara que el detector deja de ver se borra a los maxMisses aunque el flujo la siga`() {
        frame(listOf(face), null)
        repeat(maxMisses) { frame(emptyList(), translation(0f)) }
        assertEquals(maxMisses, tracker.tracks.single().misses)                // aún tapada
        assertTrue(frame(emptyList(), translation(0f)).isEmpty())              // la siguiente, ya no
        assertTrue(tracker.tracks.isEmpty())
    }

    @Test
    fun `al detectarla, sus puntos se reponen en la caja de la deteccion`() {
        frame(listOf(face), null)
        frame(emptyList(), translation(10f))
        val id = tracker.tracks.single().id
        // El detector la ve algo desplazada respecto a donde la había llevado el flujo (110): manda el detector…
        val detected = face.copy(x = face.x + 16f)
        frame(listOf(detected), translation(10f))
        assertEquals(id, tracker.tracks.single().id)
        assertBox(detected, tracker.tracks.single().box)
        // …y el flujo sigue desde esa caja, no desde la vieja.
        frame(emptyList(), translation(5f))
        assertBox(detected.copy(x = detected.x + 5f), tracker.tracks.single().box)
    }

    @Test
    fun `una cara nueva se tapa en su fotograma aunque no sea clave para las demas`() {
        frame(listOf(face), null)
        val other = Box(400f, 100f, 60f, 60f)
        val cover = frame(listOf(other), translation(0f))
        assertEquals(2, cover.size)
        assertTrue(cover.any { it.x < other.x && it.right > other.right })
    }
    @Test
    fun `con varias caras, una sola llamada al flujo por fotograma, y cada una sigue a sus puntos`() {
        val faces = List(6) { Box(20f + 100f * it, 100f, 60f, 60f) }
        frame(faces, null)
        var calls = 0
        val counted = PointFlow { p -> calls++; translation(7f, 3f).track(p) }
        frame(emptyList(), counted)
        assertEquals(1, calls)
        assertEquals(faces.size, tracker.tracks.size)
        for ((t, f) in tracker.tracks.zip(faces)) assertBox(f.copy(x = f.x + 7f, y = f.y + 3f), t.box)
        assertFalse(flow.failed)
    }

    @Test
    fun `en un fotograma clave solo se sigue a las que el detector no ve`() {
        val a = Box(20f, 100f, 60f, 60f)
        val b = Box(300f, 100f, 60f, 60f)
        frame(listOf(a, b), null)
        var points = 0
        val counted = PointFlow { p -> points += p.size / 2; translation(0f).track(p) }
        frame(listOf(a), counted)                     // b, sin detección: solo sus 9 puntos
        assertEquals(9, points)
    }
}
