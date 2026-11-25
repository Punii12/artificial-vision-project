package dev.outis.camera

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.nio.ByteBuffer

class RowCopyTest {

    /** Plano de `rows` filas: cada fila tiene `rowBytes` bytes útiles (valor = fila*10 + columna) y relleno 0xFF. */
    private fun plane(rows: Int, rowBytes: Int, rowStride: Int, lastRowPadded: Boolean): ByteBuffer {
        val size = (rows - 1) * rowStride + if (lastRowPadded) rowStride else rowBytes
        val data = ByteArray(size) { 0xFF.toByte() }
        for (r in 0 until rows) for (c in 0 until rowBytes) data[r * rowStride + c] = (r * 10 + c).toByte()
        return ByteBuffer.wrap(data)
    }

    private fun expected(rows: Int, rowBytes: Int) =
        ByteArray(rows * rowBytes) { i -> ((i / rowBytes) * 10 + i % rowBytes).toByte() }

    @Test
    fun `sin relleno copia todo de golpe`() {
        val dst = ByteArray(3 * 4)
        copyRows(plane(3, 4, 4, lastRowPadded = true), rowStride = 4, rowBytes = 4, rows = 3, dst = dst)
        assertArrayEquals(expected(3, 4), dst)
    }

    @Test
    fun `con relleno descarta los bytes de relleno`() {
        val dst = ByteArray(3 * 4)
        copyRows(plane(3, 4, 7, lastRowPadded = true), rowStride = 7, rowBytes = 4, rows = 3, dst = dst)
        assertArrayEquals(expected(3, 4), dst)
    }

    @Test
    fun `funciona si la ultima fila no trae relleno`() {
        val dst = ByteArray(3 * 4)
        copyRows(plane(3, 4, 7, lastRowPadded = false), rowStride = 7, rowBytes = 4, rows = 3, dst = dst)
        assertArrayEquals(expected(3, 4), dst)
    }

    @Test
    fun `no mueve la posicion del buffer original`() {
        val src = plane(3, 4, 7, lastRowPadded = true)
        copyRows(src, rowStride = 7, rowBytes = 4, rows = 3, dst = ByteArray(12))
        assertEquals(0, src.position())
    }
}
