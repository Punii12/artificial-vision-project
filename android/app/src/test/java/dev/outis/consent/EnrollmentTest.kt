package dev.outis.consent

import dev.outis.Config
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class EnrollmentTest {

    private val face = floatArrayOf(1f, 0.1f, 0f, 0f)
    private val faceAgain = floatArrayOf(0.95f, 0.15f, 0.02f, 0f)
    private val someoneElse = floatArrayOf(0f, 0f, 1f, 0f)
    private val wide = Config.ENROLL_MIN_FACE_PX + 20f

    @Test
    fun `reune las firmas de una cara, separadas en el tiempo`() {
        val e = Enrollment("Ana", 0)
        var t = 0L
        var status: Enrollment.Status = Enrollment.Status.Capturing(0)
        repeat(Config.ENROLL_SAMPLES) {
            status = e.offer(t, 1, wide, true, if (it % 2 == 0) face else faceAgain)
            // Demasiado pronto: no suma (si sumara, el alta acabaría antes de tiempo).
            if (!e.finished) assertEquals(Enrollment.Status.Capturing(it + 1), e.offer(t + 10, 1, wide, true, face))
            t += Config.ENROLL_SPACING_MS
        }
        assertTrue(status is Enrollment.Status.Done)
        assertEquals(Config.ENROLL_SAMPLES, (status as Enrollment.Status.Done).embeddings.size)
        assertTrue(e.finished)
    }

    @Test
    fun `con dos caras en plano no avanza y empieza de nuevo`() {
        val e = Enrollment("Ana", 0)
        e.offer(0, 1, wide, true, face)
        e.offer(400, 1, wide, true, face)
        val waiting = e.offer(800, 2, wide, true, face)
        assertEquals(Enrollment.Status.Waiting(Enrollment.Reason.SEVERAL_FACES, 0), waiting)
    }

    @Test
    fun `lejos, de perfil o sin cara, espera`() {
        val e = Enrollment("Ana", 0)
        assertEquals(Enrollment.Reason.NO_FACE, (e.offer(0, 0, 0f, false, null) as Enrollment.Status.Waiting).reason)
        assertEquals(Enrollment.Reason.TOO_FAR, (e.offer(0, 1, 30f, true, face) as Enrollment.Status.Waiting).reason)
        assertEquals(Enrollment.Reason.NOT_FRONTAL, (e.offer(0, 1, wide, false, null) as Enrollment.Status.Waiting).reason)
    }

    @Test
    fun `si cambia la persona a mitad, se descartan las firmas anteriores`() {
        val e = Enrollment("Ana", 0)
        e.offer(0, 1, wide, true, face)
        e.offer(400, 1, wide, true, face)
        assertEquals(Enrollment.Status.Capturing(1), e.offer(800, 1, wide, true, someoneElse))
    }

    @Test
    fun `se acaba el tiempo`() {
        val e = Enrollment("Ana", 0)
        assertEquals(Enrollment.Status.TimedOut, e.offer(Config.ENROLL_TIMEOUT_MS + 1, 1, wide, true, face))
        assertTrue(e.finished)
    }
}
