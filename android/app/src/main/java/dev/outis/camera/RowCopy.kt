package dev.outis.camera

import java.nio.ByteBuffer

/**
 * Copia `rows` filas de `rowBytes` bytes desde un plano de imagen con `rowStride` bytes por fila
 * (≥ rowBytes, por el relleno que añade la cámara) a un array compacto.
 * La última fila del plano puede venir sin relleno, así que nunca se lee más allá de su rowBytes.
 * No modifica la posición de `src`.
 */
fun copyRows(src: ByteBuffer, rowStride: Int, rowBytes: Int, rows: Int, dst: ByteArray) {
    require(rowStride >= rowBytes) { "rowStride ($rowStride) < rowBytes ($rowBytes)" }
    require(dst.size >= rowBytes * rows) { "dst demasiado pequeño" }
    val buf = src.duplicate()
    if (rowStride == rowBytes) {
        buf.position(0)
        buf.get(dst, 0, rowBytes * rows)
        return
    }
    for (r in 0 until rows) {
        buf.position(r * rowStride)
        buf.get(dst, r * rowBytes, rowBytes)
    }
}
