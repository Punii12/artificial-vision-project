package dev.outis.detect

import org.opencv.core.Mat
import java.io.Closeable
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * Busca matrículas (PlateFinder) en un hilo aparte, para que el fotograma no tenga que esperar a la CNN
 * (~45 ms en el PC, varias veces más en el móvil). Mientras tanto, PlateTracker mueve las máscaras con el flujo óptico.
 *
 * Se usa desde el hilo de análisis, en cada fotograma:
 * 1. `poll()`: el resultado de la última búsqueda, una sola vez, o null si aún no ha acabado;
 * 2. `offer(rgba, i)`: si está libre, copia el fotograma (SIN pixelar todavía) y empieza a buscar en él.
 * No acepta un fotograma nuevo mientras haya un resultado sin recoger: el que llama guarda datos del
 * fotograma buscado (su gris, para traer el resultado hasta el fotograma actual) y no deben pisarse.
 *
 * Si una búsqueda falla, `poll()` lanza su excepción (una vez): el Pipeline no pinta fotogramas hasta que
 * otra búsqueda vaya bien (fail-closed).
 */
class PlateWorker(private val finder: PlateFinder) : Closeable {

    /** Lo hallado en el fotograma `frameIndex`, y lo que tardó la búsqueda. */
    class Result(val frameIndex: Long, val found: PlateFinder.Found, val ms: Float)

    private val executor = Executors.newSingleThreadExecutor { r -> Thread(r, "outis-matriculas") }

    // Copia del fotograma buscado. Solo la toca el hilo de búsqueda mientras `busy`; el de análisis, solo
    // cuando no lo está (en `offer`).
    private val frame = Mat()
    private val busy = AtomicBoolean(false)
    private val result = AtomicReference<Result?>(null)
    private val error = AtomicReference<Throwable?>(null)

    /** Hilo de análisis. El último resultado (una sola vez), o null. Lanza la excepción si la búsqueda falló. */
    fun poll(): Result? {
        error.getAndSet(null)?.let { throw IllegalStateException("La búsqueda de matrículas ha fallado", it) }
        return result.getAndSet(null)
    }

    /** Hilo de análisis. Si está libre y no hay nada sin recoger, copia `rgba` y busca en ella. Devuelve si la ha cogido. */
    fun offer(rgba: Mat, frameIndex: Long): Boolean {
        if (!busy.compareAndSet(false, true)) return false
        // El hilo de búsqueda deja el resultado ANTES de soltar `busy`: si hemos cogido `busy`, ya se ve.
        if (result.get() != null || error.get() != null) {
            busy.set(false)
            return false
        }
        rgba.copyTo(frame)
        executor.execute {
            try {
                val t0 = System.nanoTime()
                val found = finder.find(frame)
                result.set(Result(frameIndex, found, (System.nanoTime() - t0) / 1e6f))
            } catch (t: Throwable) {
                error.set(t)
            } finally {
                busy.set(false)
            }
        }
        return true
    }

    /** Termina la búsqueda en curso (si hay) y no acepta más. */
    override fun close() = executor.shutdown()
}
