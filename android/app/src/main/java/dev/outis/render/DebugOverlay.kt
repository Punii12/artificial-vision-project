package dev.outis.render

import dev.outis.geom.Box

/**
 * Lo que se dibuja encima del fotograma con "Depuración". Va solo a la pantalla, sobre el lienzo:
 * nunca se escribe en el fotograma (y por tanto tampoco acabará en la grabación).
 */
class DebugOverlay(val lines: List<String>, val boxes: List<DebugBox>)

/** Cómo sabe el tracker dónde está la cara en este fotograma. Cada uno se pinta de un color. */
enum class TrackState {
    /** YuNet la ha detectado (verde). */
    DETECTED,

    /** YuNet no, pero la NCC la ha encontrado (cian). */
    RELOCALIZED,

    /** Ni YuNet ni la NCC: posición predicha a velocidad constante (naranja). */
    PREDICTED,

    /** Una matrícula (magenta), detectada o movida con el flujo óptico. */
    PLATE,

    /** Un vehículo de la última búsqueda (azul), donde estaba en el fotograma buscado. No se tapa. */
    CAR,

    /** Una cara destapada con consentimiento: gesto o lista blanca (blanco). No se tapa. */
    VISIBLE,

    /** Una mano que ha visto MediaPipe, con su gesto (amarillo). No se tapa. */
    HAND,
}

/** Caja en coordenadas del fotograma. */
class DebugBox(val box: Box, val label: String, val state: TrackState)
