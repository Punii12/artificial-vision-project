package dev.outis.detect

import dev.outis.Config
import dev.outis.geom.Box
import dev.outis.geom.IntRect
import dev.outis.geom.IntSize
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

// Kotlin puro: se testea con JUnit en el PC. Gemelo de lab/anon/plate_search.py (combine, combine_single;
// mismos casos de test).

/** Un vehículo hallado por la cabeza de vehículos de la CNN de matrículas. No se tapa: solo dice dónde buscar. */
data class Vehicle(val box: Box, val score: Float)

/** Una matrícula hallada en un fotograma, en sus coordenadas. */
data class PlateHit(val box: Box, val score: Float)

/**
 * Qué matrículas tapar, a partir de los vehículos (ARCHITECTURE §3.7). La CNN da vehículos y matrículas en una
 * pasada sobre el fotograma; después, en el recorte ampliado de cada vehículo estrecho (smallVehicleCrops), busca
 * sus matrículas pequeñas. Una matrícula cuenta:
 * - si cae dentro de un vehículo (≥ PLATE_IN_CAR_FRACTION de su área, con la caja del vehículo ampliada
 *   VEHICLE_GATE_MARGIN) y pasa PLATE_IN_CAR_THRESHOLD (VEHICLE_CROP_THRESHOLD si sale de un recorte);
 * - o en cualquier sitio si pasa PLATE_FULL_THRESHOLD (coches tan cercanos que no se ven enteros).
 * Si la misma matrícula sale dos veces, se queda una (NMS).
 *
 * Hubo una "zona probable" (tapar la franja de la matrícula de un vehículo cercano sin matrícula encontrada):
 * se quitó el 2026-12-03, porque en el móvil salía enorme y molesta, y en lab/ no tapaba ninguna matrícula más.
 */
object PlateSearch {

    /** Fracción del área de `inner` que cae dentro de `outer`. */
    fun insideFraction(inner: Box, outer: Box): Float {
        val ix = min(inner.right, outer.right) - max(inner.x, outer.x)
        val iy = min(inner.bottom, outer.bottom) - max(inner.y, outer.y)
        return if (ix > 0f && iy > 0f) ix * iy / (inner.w * inner.h) else 0f
    }

    /** Píxeles que se recortan para un vehículo (su caja ampliada `margin`, dentro de la imagen), o null. */
    fun carCrop(car: Box, frameW: Int, frameH: Int, margin: Float = Config.VEHICLE_CROP_MARGIN): IntRect? =
        car.expanded(margin).toPixelRect(frameW, frameH)

    /** Factor con el que se reescala un recorte de w×h antes de la CNN. */
    fun cropScale(w: Int, h: Int): Float = min(Config.PLATE_CROP_UPSCALE, Config.PLATE_CROP_MAX_SIDE.toFloat() / max(w, h))

    /** Tamaño del recorte reescalado, o null si es tan pequeño que no puede tener una matrícula legible. */
    fun cropSize(rect: IntRect, scale: Float): IntSize? {
        if (min(rect.width, rect.height) < Config.PLATE_CROP_MIN_SIDE) return null
        return IntSize(max(1, (rect.width * scale).roundToInt()), max(1, (rect.height * scale).roundToInt()))
    }

    /** Caja hallada en el recorte reescalado a `size` → px del fotograma. */
    fun fromCrop(box: Box, rect: IntRect, size: IntSize): Box {
        val sx = size.width.toFloat() / rect.width
        val sy = size.height.toFloat() / rect.height
        return Box(rect.left + box.x / sx, rect.top + box.y / sy, box.w / sx, box.h / sy)
    }

    /**
     * Recortes (rectángulo y tamaño reescalado) de los vehículos estrechos (< VEHICLE_CROP_MAX_WIDTH), de los
     * PLATE_MAX_CROPS primeros de `cars` (vienen de más a menos seguros).
     */
    fun smallVehicleCrops(cars: List<Vehicle>, frameW: Int, frameH: Int): List<Pair<IntRect, IntSize>> =
        cars.take(Config.PLATE_MAX_CROPS).filter { it.box.w < Config.VEHICLE_CROP_MAX_WIDTH }.mapNotNull { car ->
            val rect = carCrop(car.box, frameW, frameH) ?: return@mapNotNull null
            cropSize(rect, cropScale(rect.width, rect.height))?.let { Pair(rect, it) }
        }

    /**
     * Una sola red: `cars` (los que cuentan, ≥ VEHICLE_HEAD_THRESHOLD) y `plates` (≥ el menor de los dos umbrales
     * de matrícula) salen de la pasada sobre el fotograma; `cropPlates`, de los recortes de los vehículos
     * estrechos, ya en px del fotograma.
     */
    fun combineSingle(cars: List<Vehicle>, plates: List<Detection>, cropPlates: List<Detection> = emptyList()): List<PlateHit> {
        val inCar = plates.filter { it.score >= Config.PLATE_IN_CAR_THRESHOLD } +
            cropPlates.filter { it.score >= Config.VEHICLE_CROP_THRESHOLD }
        return combine(cars, inCar, plates, Config.VEHICLE_GATE_MARGIN)
    }

    /**
     * Matrículas que tapar. `cars`: los vehículos que cuentan (ya filtrados por su umbral); `inCar`: candidatas que
     * valen si caen dentro de un vehículo (con su caja ampliada `gateMargin`); `anywhere`: candidatas que valen en
     * cualquier sitio con PLATE_FULL_THRESHOLD.
     */
    fun combine(cars: List<Vehicle>, inCar: List<Detection>, anywhere: List<Detection>, gateMargin: Float = 0f): List<PlateHit> {
        val gates = cars.map { it.box.expanded(gateMargin) }
        val candidates = inCar.filter { p -> gates.any { insideFraction(p.box, it) >= Config.PLATE_IN_CAR_FRACTION } } +
            anywhere.filter { it.score >= Config.PLATE_FULL_THRESHOLD }
        return nms(candidates.map { it.box }, candidates.map { it.score }, Config.PLATE_MERGE_NMS_IOU)
            .map { PlateHit(candidates[it].box, candidates[it].score) }
    }
}
