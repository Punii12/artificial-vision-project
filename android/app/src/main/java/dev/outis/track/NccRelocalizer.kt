package dev.outis.track

import dev.outis.Config
import dev.outis.geom.Box
import dev.outis.geom.Geometry
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Tracker v2 (CLAUDE.md §5.2): vuelve a encontrar por NCC una cara que YuNet ha perdido.
 *
 * Cada track guarda una plantilla en gris de su cara, tomada de una detección de YuNet y renovada cada
 * NCC_TEMPLATE_EVERY fotogramas mientras se sigue detectando. Si YuNet lo pierde, se busca la plantilla en una
 * ventana de NCC_SEARCH_SCALE veces su tamaño alrededor de la posición predicha, y se acepta si NCC ≥ NCC_MIN_SCORE.
 *
 * La NCC es Imgproc.matchTemplate con TM_CCOEFF_NORMED, que equivale a lab/anon/ncc.py::ncc_map (hecha a mano
 * con NumPy y comprobada frente a OpenCV en test_ncc.py).
 *
 * Uso por fotograma, en el hilo de análisis: `prepare(rgba)` → `tracker.update(detecciones, this)` →
 * `updateTemplates(tracker.tracks)`. Crea Mats: construir solo después de cargar OpenCV.
 */
class NccRelocalizer : Relocalizer {

    private val small = Mat()
    private val gray = Mat()
    private val result = Mat()
    private val mean = MatOfDouble()
    private val std = MatOfDouble()
    private val templates = HashMap<Int, Mat>()

    // Píxeles de la imagen de NCC por píxel del fotograma.
    private var sx = 1f
    private var sy = 1f

    /** Una vez por fotograma, antes de tracker.update: la imagen en gris, reducida, donde se busca. */
    fun prepare(rgba: Mat) {
        val size = Geometry.detectionSize(rgba.cols(), rgba.rows(), Config.NCC_LONG_SIDE)
        Imgproc.resize(rgba, small, Size(size.width.toDouble(), size.height.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        Imgproc.cvtColor(small, gray, Imgproc.COLOR_RGBA2GRAY)
        sx = size.width.toFloat() / rgba.cols()
        sy = size.height.toFloat() / rgba.rows()
    }

    override fun find(trackId: Int, predicted: Box): Box? {
        val template = templates[trackId] ?: return null
        val cx = (predicted.x + predicted.w / 2) * sx
        val cy = (predicted.y + predicted.h / 2) * sy
        val window = nccSearchRect(cx, cy, template.cols(), template.rows(), Config.NCC_SEARCH_SCALE, gray.cols(), gray.rows())
            ?: return null
        val roi = gray.submat(window.top, window.bottom, window.left, window.right)
        try {
            Imgproc.matchTemplate(roi, template, result, Imgproc.TM_CCOEFF_NORMED)
        } finally {
            roi.release()
        }
        val best = Core.minMaxLoc(result)
        if (best.maxVal < Config.NCC_MIN_SCORE) return null
        // De la imagen de NCC al fotograma. La caja es la de la plantilla, en la posición encontrada.
        return Box(
            ((window.left + best.maxLoc.x) / sx).toFloat(),
            ((window.top + best.maxLoc.y) / sy).toFloat(),
            template.cols() / sx,
            template.rows() / sy,
        )
    }

    /**
     * Después de tracker.update: plantillas de los tracks que YuNet ha detectado en este fotograma (la primera
     * vez y luego cada NCC_TEMPLATE_EVERY fotogramas), y fuera las de los tracks que ya no existen.
     */
    fun updateTemplates(tracks: List<Track>) {
        val alive = tracks.mapTo(HashSet()) { it.id }
        val dead = templates.keys.filter { it !in alive }
        for (id in dead) templates.remove(id)?.release()

        for (track in tracks) {
            if (track.misses != 0) continue   // solo de detecciones de YuNet: así la plantilla no deriva
            if (track.id in templates && track.age % Config.NCC_TEMPLATE_EVERY != 0) continue
            val rect = track.box.scaled(sx, sy).toPixelRect(gray.cols(), gray.rows()) ?: continue
            if (rect.width < Config.NCC_MIN_TEMPLATE_PX || rect.height < Config.NCC_MIN_TEMPLATE_PX) continue
            val crop = gray.submat(rect.top, rect.bottom, rect.left, rect.right)
            try {
                // Una plantilla lisa encajaría en cualquier sitio (OpenCV da NCC = 1 en todas partes).
                Core.meanStdDev(crop, mean, std)
                if (std.toArray()[0] < Config.NCC_MIN_TEMPLATE_STD) continue
                templates.put(track.id, crop.clone())?.release()
            } finally {
                crop.release()
            }
        }
    }

    /** Olvida todas las plantillas (al apagar la NCC desde "Depuración"). */
    fun clear() {
        for (t in templates.values) t.release()
        templates.clear()
    }
}
