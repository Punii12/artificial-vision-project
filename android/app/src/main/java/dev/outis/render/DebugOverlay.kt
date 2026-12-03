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

    /** La zona probable de la matrícula de un vehículo cercano en el que no se ha encontrado (amarillo). */
    PLATE_ZONE,

    /** Un vehículo de la última búsqueda (azul), donde estaba en el fotograma buscado. No se tapa. */
    CAR,
}

/** Caja en coordenadas del fotograma. */
class DebugBox(val box: Box, val label: String, val state: TrackState)
