package dev.outis.detect

import dev.outis.Config
import dev.outis.geom.Box
import dev.outis.geom.IntRect
import dev.outis.geom.IntSize
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

// Kotlin puro: se testea con JUnit en el PC. Gemelo de lab/anon/plate_search.py (mismos casos de test).

/** Lo que se tapa por una matrícula: una matrícula hallada, o la zona probable de un vehículo sin ella. */
enum class PlateKind { PLATE, ZONE }

/** Una matrícula (o zona) hallada en un fotograma, en sus coordenadas. */
data class PlateHit(val box: Box, val score: Float, val kind: PlateKind)

/**
 * Dónde buscar matrículas y qué tapar, a partir de los vehículos (ARCHITECTURE §3.7):
 * 1. la CNN en el recorte de cada vehículo (ampliado y reescalado), quedándose con lo que cae dentro de alguno;
 * 2. la CNN en la imagen entera reducida, solo con puntuación alta (coches tan cerca que NanoDet no los ve);
 * 3. NMS entre ambas;
 * 4. zona probable en los vehículos seguros y cercanos sin matrícula (fail-closed).
 */
object PlateSearch {

    /** Fracción del área de `inner` que cae dentro de `outer`. */
    fun insideFraction(inner: Box, outer: Box): Float {
        val ix = min(inner.right, outer.right) - max(inner.x, outer.x)
        val iy = min(inner.bottom, outer.bottom) - max(inner.y, outer.y)
        return if (ix > 0f && iy > 0f) ix * iy / (inner.w * inner.h) else 0f
    }

    /** Píxeles que se recortan para un vehículo (su caja ampliada, dentro de la imagen), o null. */
    fun carCrop(car: Box, frameW: Int, frameH: Int, margin: Float = Config.PLATE_CROP_MARGIN): IntRect? =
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

    /** La franja del vehículo donde suele estar la matrícula. */
    fun plateZone(car: Box): Box = Box(
        car.x + Config.PLATE_ZONE_X0 * car.w,
        car.y + Config.PLATE_ZONE_Y0 * car.h,
        (Config.PLATE_ZONE_X1 - Config.PLATE_ZONE_X0) * car.w,
        (Config.PLATE_ZONE_Y1 - Config.PLATE_ZONE_Y0) * car.h,
    )

    /**
     * Matrículas y zonas que tapar. `cars`: vehículos (ya ≥ CAR_SCORE_THRESHOLD); `cropPlates`: matrículas de
     * los recortes, en px del fotograma; `fullPlates`: las de la imagen entera. Puntuaciones ya ≥ el umbral
     * de la CNN; aquí se aplican los demás.
     */
    fun combine(cars: List<Vehicle>, cropPlates: List<Detection>, fullPlates: List<Detection>): List<PlateHit> {
        val candidates = cropPlates.filter { p -> inSomeCar(p.box, cars) } +
            fullPlates.filter { it.score >= Config.PLATE_FULL_THRESHOLD }
        val plates = nms(candidates.map { it.box }, candidates.map { it.score }, Config.PLATE_MERGE_NMS_IOU)
            .map { PlateHit(candidates[it].box, candidates[it].score, PlateKind.PLATE) }
        val zones = cars.filter { car ->
            car.score >= Config.CAR_ZONE_THRESHOLD && car.box.w >= Config.CAR_ZONE_MIN_WIDTH &&
                plates.none { insideFraction(it.box, car.box) >= Config.PLATE_IN_CAR_FRACTION }
        }.map { PlateHit(plateZone(it.box), it.score, PlateKind.ZONE) }
        return plates + zones
    }

    private fun inSomeCar(box: Box, cars: List<Vehicle>) = cars.any {
        it.score >= Config.CAR_SCORE_THRESHOLD && insideFraction(box, it.box) >= Config.PLATE_IN_CAR_FRACTION
    }
}
