package dev.outis.detect

import dev.outis.geom.Box

// Kotlin puro: se testea con JUnit en el PC. Gemelo de lab/anon/nms.py (mismos casos de test),
// que a su vez se comprueba frente a cv2.dnn.NMSBoxes.

/**
 * Supresión de no máximos: índices de las cajas que se quedan, de mayor a menor puntuación.
 *
 * Se recorren de mayor a menor puntuación, y una caja se descarta si su IoU con alguna de las ya elegidas
 * pasa de `iouThreshold`. Con puntuaciones iguales, gana la que va antes en la lista.
 */
fun nms(boxes: List<Box>, scores: List<Float>, iouThreshold: Float): List<Int> {
    require(boxes.size == scores.size) { "Una puntuación por caja" }
    val order = boxes.indices.sortedByDescending { scores[it] }   // sortedBy es estable: los empates, en orden
    val keep = ArrayList<Int>()
    for (i in order) {
        if (keep.all { boxes[i].iou(boxes[it]) <= iouThreshold }) keep += i
    }
    return keep
}
