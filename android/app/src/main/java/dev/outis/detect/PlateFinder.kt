package dev.outis.detect

import dev.outis.Config
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.min

/**
 * Busca las matrículas de un fotograma (ARCHITECTURE §3.7; equivale a lab/eval/plate_cars_eval.py::
 * find_plates_single):
 * 1. una pasada de la CNN sobre el fotograma da matrículas y vehículos;
 * 2. en el recorte ampliado de cada vehículo estrecho, otra pasada busca sus matrículas pequeñas;
 * 3. PlateSearch.combineSingle se queda con las que caen dentro de un vehículo, o con las muy seguras en
 *    cualquier sitio.
 *
 * En el PC tarda ~55 ms (con NanoDet aparte, ~100). Va en un hilo aparte (PlateWorker). Uso desde un solo hilo.
 */
class PlateFinder(private val cnn: PlateDetector) {

    /** Lo hallado en un fotograma: vehículos (para el overlay) y lo que hay que tapar. */
    class Found(val cars: List<Vehicle>, val hits: List<PlateHit>)

    private val rgb = Mat()
    private val crop = Mat()

    fun find(rgba: Mat): Found {
        Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)
        val found = cnn.detect(rgb, min(Config.PLATE_IN_CAR_THRESHOLD, Config.PLATE_FULL_THRESHOLD))
        val cropPlates = ArrayList<Detection>()
        for ((rect, size) in PlateSearch.smallVehicleCrops(found.vehicles, rgb.cols(), rgb.rows())) {
            val roi = rgb.submat(rect.top, rect.bottom, rect.left, rect.right)
            val interpolation = if (size.width > rect.width) Imgproc.INTER_LINEAR else Imgproc.INTER_AREA
            Imgproc.resize(roi, crop, Size(size.width.toDouble(), size.height.toDouble()), 0.0, 0.0, interpolation)
            roi.release()
            for (d in cnn.detectPlates(crop, Config.VEHICLE_CROP_THRESHOLD)) {
                cropPlates += Detection(PlateSearch.fromCrop(d.box, rect, size), d.score, null)
            }
        }
        return Found(found.vehicles, PlateSearch.combineSingle(found.vehicles, found.plates, cropPlates))
    }
}

/** Para el overlay: "vehículo 0,45". */
val Vehicle.label: String get() = "vehículo %.2f".format(score)
