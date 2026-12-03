package dev.outis.detect

import dev.outis.Config
import dev.outis.geom.Geometry
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Busca las matrículas de un fotograma a partir de los vehículos (ARCHITECTURE §3.7; equivale a
 * lab/eval/plate_cars_eval.py::find_plates):
 * 1. vehículos con NanoDet;
 * 2. la CNN de matrículas en el recorte de cada uno (ampliado y reescalado);
 * 3. la CNN en el fotograma entero reducido, aceptando solo lo muy seguro;
 * 4. PlateSearch.combine: lo que cae dentro de vehículos, lo muy seguro, y zonas probables.
 *
 * Tarda ~100 ms en el PC, así que va en un hilo aparte (PlateWorker). Uso desde un solo hilo.
 */
class PlateFinder(private val cars: CarDetector, private val plates: PlateDetector) {

    /** Lo hallado en un fotograma: vehículos (para el overlay) y lo que hay que tapar. */
    class Found(val cars: List<Vehicle>, val hits: List<PlateHit>)

    private val rgb = Mat()
    private val crop = Mat()
    private val small = Mat()

    fun find(rgba: Mat): Found {
        val w = rgba.cols()
        val h = rgba.rows()
        Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)
        val vehicles = cars.detect(rgba)

        val cropPlates = ArrayList<Detection>()
        for (car in vehicles) {
            val rect = PlateSearch.carCrop(car.box, w, h) ?: continue
            val size = PlateSearch.cropSize(rect, PlateSearch.cropScale(rect.width, rect.height)) ?: continue
            val roi = rgb.submat(rect.top, rect.bottom, rect.left, rect.right)
            val interpolation = if (size.width > rect.width) Imgproc.INTER_LINEAR else Imgproc.INTER_AREA
            Imgproc.resize(roi, crop, Size(size.width.toDouble(), size.height.toDouble()), 0.0, 0.0, interpolation)
            roi.release()
            for (d in plates.detect(crop)) cropPlates += Detection(PlateSearch.fromCrop(d.box, rect, size), d.score, null)
        }

        val ds = Geometry.detectionSize(w, h, Config.PLATE_FULL_LONG_SIDE)
        Imgproc.resize(rgb, small, Size(ds.width.toDouble(), ds.height.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val sx = w.toFloat() / ds.width
        val sy = h.toFloat() / ds.height
        val full = plates.detect(small, Config.PLATE_FULL_THRESHOLD).map { Detection(it.box.scaled(sx, sy), it.score, null) }

        return Found(vehicles, PlateSearch.combine(vehicles, cropPlates, full))
    }
}

/** Para el overlay: la caja de un vehículo. */
val Vehicle.label: String get() = "%s %.2f".format(VEHICLE_NAMES[cls] ?: "vehículo", score)

private val VEHICLE_NAMES = mapOf(2 to "coche", 3 to "moto", 5 to "autobús", 7 to "camión")

