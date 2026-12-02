package dev.outis.detect

import dev.outis.Config
import dev.outis.geom.Box
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfRect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.CascadeClassifier

/**
 * Modo clásico (demostración, CLAUDE.md §5.1): Viola-Jones con las cascadas Haar de OpenCV. Deja escapar
 * más caras que YuNet; en la interfaz se avisa con "modo clásico (demo)".
 *
 * Frontal ∪ perfil ∪ perfil sobre la imagen espejada (la cascada de perfil solo ve caras mirando hacia un
 * lado), y NMS sobre la unión. Cada cascada es lab/anon/haar.py::detect, que la reproduce en NumPy y da
 * exactamente lo mismo (lab/tests/test_haar.py); el NMS es lab/anon/nms.py::nms (gemelo de Nms.kt).
 *
 * La puntuación de cada caja, para el NMS, es el número de detecciones que se agruparon en ella (cuantas
 * más, más fiable). Uso desde un solo hilo (el de análisis).
 */
class HaarFaceDetector(frontalPath: String, profilePath: String) : FaceDetector {

    private val frontal = CascadeClassifier(frontalPath)
    private val profile = CascadeClassifier(profilePath)
    private val gray = Mat()
    private val mirrored = Mat()
    private val found = MatOfRect()
    private val votes = MatOfInt()

    init {
        check(!frontal.empty()) { "No se pudo cargar $frontalPath" }
        check(!profile.empty()) { "No se pudo cargar $profilePath" }
    }

    override fun detect(bgr: Mat): List<Detection> {
        Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
        val boxes = ArrayList<Box>()
        val scores = ArrayList<Float>()
        run(frontal, gray, mirror = false, boxes, scores)
        run(profile, gray, mirror = false, boxes, scores)
        Core.flip(gray, mirrored, 1)
        run(profile, mirrored, mirror = true, boxes, scores)
        return nms(boxes, scores, Config.CLASSIC_NMS_IOU).map { Detection(boxes[it], scores[it], landmarks = null) }
    }

    /** Detecta con `cascade` en `image` y añade las cajas en coordenadas de la imagen sin espejar. */
    private fun run(cascade: CascadeClassifier, image: Mat, mirror: Boolean, boxes: MutableList<Box>, scores: MutableList<Float>) {
        cascade.detectMultiScale2(
            image, found, votes, Config.HAAR_SCALE_FACTOR, Config.HAAR_MIN_NEIGHBORS, 0, Size(), Size(),
        )
        val rects = found.toArray()
        // Sin detecciones, OpenCV deja `votes` vacío y sin memoria (0×1, data = null), y MatOfInt.toArray()
        // lanza en vez de devolver un array vacío: cada fotograma sin caras se descartaba y la imagen se congelaba.
        if (rects.isEmpty()) return
        val n = votes.toArray()
        check(rects.size == n.size) { "detectMultiScale2: ${rects.size} cajas y ${n.size} votos" }
        for (i in rects.indices) {
            val r = rects[i]
            // En la imagen espejada, x cuenta desde el otro borde.
            val x = if (mirror) image.cols() - r.x - r.width else r.x
            boxes += Box(x.toFloat(), r.y.toFloat(), r.width.toFloat(), r.height.toFloat())
            scores += n[i].toFloat()
        }
    }
}
