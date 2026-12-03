package dev.outis.track

import dev.outis.Config
import dev.outis.detect.PlateHit
import dev.outis.geom.Box
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PlateTrackerTest {

    private val plate = Box(100f, 200f, 60f, 15f)

    /** Esquinas falsas: una rejilla de 3×3 dentro de la caja. */
    private val grid = CornerFinder { box, max ->
        val pts = ArrayList<Float>()
        for (gy in 1..3) for (gx in 1..3) {
            pts += box.x + box.w * gx / 4
            pts += box.y + box.h * gy / 4
        }
        pts.take(2 * max).toFloatArray()
    }

    private fun translation(dx: Float, dy: Float) = PointFlow { p -> FloatArray(p.size) { if (it % 2 == 0) p[it] + dx else p[it] + dy } }

    /** Escala `s` alrededor de (cx, cy) y luego desplaza (dx, dy). */
    private fun scaling(s: Float, cx: Float, cy: Float, dx: Float = 0f, dy: Float = 0f) = PointFlow { p ->
        FloatArray(p.size) { if (it % 2 == 0) cx + (p[it] - cx) * s + dx else cy + (p[it] - cy) * s + dy }
    }

    private val lost = PointFlow { p -> FloatArray(p.size) { Float.NaN } }

    private fun hit(box: Box) = PlateHit(box, 0.9f)

    private fun assertBox(expected: Box, actual: Box, tol: Float = 1e-3f) {
        assertEquals(expected.x, actual.x, tol)
        assertEquals(expected.y, actual.y, tol)
        assertEquals(expected.w, actual.w, tol)
        assertEquals(expected.h, actual.h, tol)
    }

    /** Un tracker con una matrícula encontrada en el fotograma actual (sin movimiento desde la búsqueda). */
    private fun trackerWithPlate(): PlateTracker =
        PlateTracker().also { it.detected(listOf(hit(plate)), translation(0f, 0f), grid, grid) }

    @Test
    fun `una matricula nueva se tapa con su margen`() {
        val t = trackerWithPlate()
        assertEquals(1, t.tracks.size)
        assertBox(plate, t.tracks[0].box)
        assertBox(plate.expanded(Config.PLATE_ANON_MARGIN), t.covers()[0])
        assertTrue(t.tracks[0].pointCount > 0)
    }

    @Test
    fun `cada fotograma la caja sigue a sus puntos`() {
        val t = trackerWithPlate()
        repeat(3) { t.step(translation(12f, -5f), grid) }
        assertBox(plate.copy(x = plate.x + 36f, y = plate.y - 15f), t.tracks[0].box)
        assertEquals(0, t.tracks[0].lostFrames)
    }

    @Test
    fun `la caja crece y encoge con sus puntos, sin pasar del limite por fotograma`() {
        val t = trackerWithPlate()
        val cx = plate.x + plate.w / 2
        val cy = plate.y + plate.h / 2
        t.step(scaling(1.1f, cx, cy), grid)
        assertBox(Box(cx - plate.w * 1.1f / 2, cy - plate.h * 1.1f / 2, plate.w * 1.1f, plate.h * 1.1f), t.tracks[0].box)
        val b = t.tracks[0].box
        t.step(scaling(2f, b.x + b.w / 2, b.y + b.h / 2), grid)              // un zoom imposible: se acota
        assertEquals(b.w * Config.FLOW_MAX_SCALE_STEP, t.tracks[0].box.w, 1e-3f)
    }

    @Test
    fun `un punto mal seguido no arrastra la caja`() {
        val t = trackerWithPlate()
        val wild = PointFlow { p -> FloatArray(p.size) { i -> if (i == 0) p[i] + 300f else p[i] + 4f } }
        t.step(wild, grid)
        assertBox(plate.copy(x = plate.x + 4f, y = plate.y + 4f), t.tracks[0].box)
    }

    @Test
    fun `sin flujo la mascara crece y al final se borra`() {
        val t = trackerWithPlate()
        t.step(lost, grid)
        t.step(lost, grid)
        assertEquals(2, t.tracks[0].lostFrames)
        assertBox(plate, t.tracks[0].box)                                     // se queda donde estaba…
        assertBox(plate.expanded(Config.PLATE_ANON_MARGIN + 2 * Config.FLOW_LOST_GROWTH), t.covers()[0])   // …y crece
        repeat(Config.FLOW_MAX_LOST) { t.step(lost, grid) }
        assertTrue(t.tracks.isEmpty())
    }

    @Test
    fun `el crecimiento sin flujo tiene tope y se recupera al volver el flujo`() {
        val t = trackerWithPlate()
        repeat(Config.FLOW_MAX_LOST) { t.step(lost, grid) }
        assertBox(plate.expanded(Config.PLATE_ANON_MARGIN + Config.FLOW_LOST_MAX_GROWTH), t.covers()[0])
        t.step(translation(1f, 0f), grid)
        assertEquals(0, t.tracks[0].lostFrames)
        assertBox(plate.copy(x = plate.x + 1f).expanded(Config.PLATE_ANON_MARGIN), t.covers()[0])
    }

    @Test
    fun `una busqueda atrasada se trae hasta el fotograma actual y corrige el track`() {
        val t = trackerWithPlate()
        val id = t.tracks[0].id
        repeat(5) { t.step(translation(10f, 0f), grid) }                     // el coche se mueve 50 px…
        // …y llega una búsqueda del fotograma de antes de moverse, con la matrícula algo más ajustada.
        val found = plate.copy(y = plate.y + 1f)
        t.detected(listOf(hit(found)), translation(50f, 0f), grid, grid)
        assertEquals(1, t.tracks.size)
        assertEquals(id, t.tracks[0].id)
        assertBox(found.copy(x = found.x + 50f), t.tracks[0].box)
        assertEquals(0, t.tracks[0].missedDetections)
    }

    @Test
    fun `si no se puede traer, se tapa con margen de mas`() {
        val t = PlateTracker()
        t.detected(listOf(hit(plate)), lost, grid, grid)
        assertBox(plate.expanded(Config.FLOW_FORWARD_FAIL_MARGIN), t.tracks[0].box)
    }

    @Test
    fun `aguanta unas busquedas sin encontrarla y luego se borra`() {
        val t = trackerWithPlate()
        repeat(Config.PLATE_MAX_MISSED_DETECTIONS) { t.detected(emptyList(), translation(0f, 0f), grid, grid) }
        assertEquals(1, t.tracks.size)
        assertEquals(Config.PLATE_MAX_MISSED_DETECTIONS, t.tracks[0].missedDetections)
        t.detected(emptyList(), translation(0f, 0f), grid, grid)
        assertTrue(t.tracks.isEmpty())
    }

    @Test
    fun `dos matriculas, cada una con su track`() {
        val t = trackerWithPlate()
        val other = Box(400f, 300f, 60f, 15f)
        t.detected(listOf(hit(other), hit(plate)), translation(0f, 0f), grid, grid)
        assertEquals(2, t.tracks.size)
        assertEquals(0, t.tracks[0].missedDetections)
        assertBox(plate, t.tracks[0].box)
        assertBox(other, t.tracks[1].box)
    }
    @Test
    fun `varias matriculas se siguen con una sola llamada al flujo`() {
        val plates = List(4) { Box(50f + 120f * it, 200f, 60f, 15f) }
        val t = PlateTracker().also { it.detected(plates.map(::hit), translation(0f, 0f), grid, grid) }
        var calls = 0
        t.step(PointFlow { p -> calls++; translation(5f, -2f).track(p) }, grid)
        assertEquals(1, calls)
        for ((track, p) in t.tracks.zip(plates)) assertBox(p.copy(x = p.x + 5f, y = p.y - 2f), track.box)
    }

    @Test
    fun `trackAll parte el resultado por grupos, y si no cuadra los da por perdidos`() {
        val groups = listOf(floatArrayOf(1f, 2f), FloatArray(0), floatArrayOf(3f, 4f, 5f, 6f))
        val moved = translation(10f, 20f).trackAll(groups)
        assertEquals(listOf(listOf(11f, 22f), emptyList(), listOf(13f, 24f, 15f, 26f)), moved.map { it.toList() })
        val broken = PointFlow { FloatArray(2) }.trackAll(groups)
        assertEquals(listOf(2, 0, 4), broken.map { it.size })
        assertTrue(broken.all { g -> g.all { it.isNaN() } })
    }
}
