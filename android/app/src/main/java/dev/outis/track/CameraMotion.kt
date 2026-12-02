package dev.outis.track

import dev.outis.Config
import dev.outis.geom.Box
import dev.outis.geom.Geometry
import dev.outis.geom.Homography
import dev.outis.geom.IntSize
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDMatch
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.features2d.DescriptorMatcher
import org.opencv.features2d.ORB
import org.opencv.imgproc.Imgproc

/**
 * Tracker v3 (CLAUDE.md §5.2): cómo se ha movido la cámara entre el fotograma anterior y este, como una
 * homografía H_t. Equivale a lab/anon/orb_homography.py::estimate_motion (comprobado allí con homografías
 * conocidas):
 * - puntos ORB en gris a MOTION_LONG_SIDE, solo FUERA de las caras (cajas ampliadas MOTION_MASK_MARGIN),
 *   porque las personas se mueven por su cuenta y falsearían el movimiento de la cámara;
 * - emparejamientos por fuerza bruta (Hamming) con el ratio test de Lowe;
 * - findHomography con RANSAC;
 * - con pocos inliers, o una H poco plausible, la identidad: mejor suponer que la cámara no se ha movido que
 *   mover las máscaras a un sitio equivocado.
 *
 * Uso por fotograma, en el hilo de análisis. Crea objetos de OpenCV: construir solo después de cargarlo.
 */
class CameraMotion {

    private val orb = ORB.create(Config.ORB_FEATURES)
    private val matcher = DescriptorMatcher.create(DescriptorMatcher.BRUTEFORCE_HAMMING)
    private val small = Mat()
    private val gray = Mat()
    private val mask = Mat()
    private val keypoints = MatOfKeyPoint()
    private val descriptors = Mat()
    private val inliers = Mat()

    // Lo del fotograma anterior.
    private var prevPoints: Array<Point>? = null
    private val prevDescriptors = Mat()
    private var prevSize: IntSize? = null

    /** Inliers de RANSAC en la última estimación (0 si no se pudo estimar). Para el overlay de depuración. */
    var lastInliers = 0
        private set

    /**
     * Homografía que lleva puntos del fotograma anterior a este, en coordenadas del fotograma.
     * `exclude`: cajas de las caras (detecciones y tracks), en coordenadas del fotograma.
     * En el primer fotograma, o si cambia el tamaño (se ha girado el móvil o cambiado de cámara), la identidad.
     */
    fun estimate(rgba: Mat, exclude: List<Box>): Homography {
        val size = Geometry.detectionSize(rgba.cols(), rgba.rows(), Config.MOTION_LONG_SIDE)
        Imgproc.resize(rgba, small, Size(size.width.toDouble(), size.height.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        Imgproc.cvtColor(small, gray, Imgproc.COLOR_RGBA2GRAY)
        val sx = size.width.toDouble() / rgba.cols()
        val sy = size.height.toDouble() / rgba.rows()

        // Máscara: 255 en toda la imagen menos en las caras ampliadas.
        mask.create(gray.rows(), gray.cols(), CvType.CV_8UC1)
        mask.setTo(Scalar(255.0))
        for (box in exclude) {
            val r = box.scaled(sx.toFloat(), sy.toFloat()).expanded(Config.MOTION_MASK_MARGIN)
                .toPixelRect(gray.cols(), gray.rows()) ?: continue
            Imgproc.rectangle(mask, Point(r.left.toDouble(), r.top.toDouble()),
                Point((r.right - 1).toDouble(), (r.bottom - 1).toDouble()), Scalar(0.0), Imgproc.FILLED)
        }
        orb.detectAndCompute(gray, mask, keypoints, descriptors)
        val points = keypoints.toArray().map { it.pt }.toTypedArray()

        val previous = prevPoints
        val motion = if (previous != null && prevSize == size) match(previous, points) else {
            lastInliers = 0
            Homography.IDENTITY
        }

        // Lo de este fotograma pasa a ser "el anterior".
        prevPoints = points
        descriptors.copyTo(prevDescriptors)
        prevSize = size
        // Estimada en la imagen reducida (x_reducida = sx · x): se pasa a coordenadas del fotograma.
        return if (motion === Homography.IDENTITY) motion else motion.rescaled(sx, sy)
    }

    /** Olvida el fotograma anterior (al apagarlo desde "Depuración"): la siguiente estimación será la identidad. */
    fun reset() {
        prevPoints = null
        prevSize = null
        lastInliers = 0
    }

    private fun match(prevPts: Array<Point>, pts: Array<Point>): Homography {
        lastInliers = 0
        if (prevDescriptors.rows() < 2 || descriptors.rows() < 2) return Homography.IDENTITY

        val knn = ArrayList<MatOfDMatch>()
        matcher.knnMatch(prevDescriptors, descriptors, knn, 2)
        val src = ArrayList<Point>()
        val dst = ArrayList<Point>()
        for (m in knn) {
            val pair = m.toArray()
            // Ratio test: solo los emparejamientos claramente mejores que el segundo candidato.
            if (pair.size == 2 && pair[0].distance < Config.MATCH_RATIO * pair[1].distance) {
                src += prevPts[pair[0].queryIdx]
                dst += pts[pair[0].trainIdx]
            }
            m.release()
        }
        if (src.size < Config.MOTION_MIN_INLIERS) return Homography.IDENTITY

        val srcMat = MatOfPoint2f(*src.toTypedArray())
        val dstMat = MatOfPoint2f(*dst.toTypedArray())
        val h = Calib3d.findHomography(srcMat, dstMat, Calib3d.RANSAC, Config.RANSAC_REPROJ_PX, inliers)
        srcMat.release()
        dstMat.release()
        if (h.empty()) return Homography.IDENTITY
        val m = DoubleArray(9)
        h.get(0, 0, m)
        h.release()

        lastInliers = Core.countNonZero(inliers)
        val motion = Homography(m)
        val ok = lastInliers >= Config.MOTION_MIN_INLIERS &&
            motion.isPlausible(Config.MOTION_MAX_SCALE_CHANGE, Config.MOTION_MAX_PERSPECTIVE)
        return if (ok) motion else Homography.IDENTITY
    }
}
