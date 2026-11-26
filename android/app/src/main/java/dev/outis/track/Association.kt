package dev.outis.track

import dev.outis.geom.Box

/**
 * Asociación greedy por IoU (Kotlin puro). Se toman todas las parejas (track, detección) con IoU ≥ `iouMin`,
 * de mayor a menor IoU, y se acepta cada una si ni su track ni su detección están ya cogidos.
 * No es la asignación óptima (eso sería el algoritmo húngaro), pero con pocas caras y movimientos
 * pequeños entre fotogramas da lo mismo.
 *
 * Devuelve, para cada track, el índice de su detección, o -1 si no tiene.
 */
fun greedyIouMatch(tracks: List<Box>, detections: List<Box>, iouMin: Float): IntArray {
    val candidates = ArrayList<Candidate>()
    for ((t, tb) in tracks.withIndex()) {
        for ((d, db) in detections.withIndex()) {
            val iou = tb.iou(db)
            if (iou >= iouMin) candidates += Candidate(iou, t, d)
        }
    }
    // Ordenación estable: con IoU empatado gana el track más antiguo (va antes en la lista).
    candidates.sortByDescending { it.iou }

    val match = IntArray(tracks.size) { -1 }
    val taken = BooleanArray(detections.size)
    for (c in candidates) {
        if (match[c.track] == -1 && !taken[c.detection]) {
            match[c.track] = c.detection
            taken[c.detection] = true
        }
    }
    return match
}

private class Candidate(val iou: Float, val track: Int, val detection: Int)
