package dev.outis.render

import dev.outis.geom.Box

/**
 * Lo que se dibuja encima del fotograma con "Depuración". Va solo a la pantalla, sobre el lienzo:
 * nunca se escribe en el fotograma (y por tanto tampoco acabará en la grabación).
 */
class DebugOverlay(val lines: List<String>, val boxes: List<DebugBox>)

/** Caja en coordenadas del fotograma. `lost`: track que no se ha detectado en este fotograma. */
class DebugBox(val box: Box, val label: String, val lost: Boolean)
