package dev.outis.consent

import dev.outis.Config
import dev.outis.geom.Box
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot

// Kotlin puro: se testea con JUnit en el PC.

/** El centro de una palma abierta, en px del fotograma. */
data class Palm(val x: Float, val y: Float)

object ConsentGeometry {

    /**
     * ¿La cara mira a la cámara? Con los 5 puntos de YuNet (ojo derecho, ojo izquierdo, nariz, comisuras; x, y):
     * los ojos casi horizontales (giro ≤ FRONTAL_MAX_ROLL_DEG) y la nariz casi a medio camino entre ellos (de
     * perfil se va hacia un lado: ≤ FRONTAL_MAX_NOSE_OFFSET veces la distancia entre los ojos).
     */
    fun isFrontal(landmarks: FloatArray?): Boolean {
        if (landmarks == null || landmarks.size < 6) return false
        val dx = landmarks[2] - landmarks[0]
        val dy = landmarks[3] - landmarks[1]
        val eyes = hypot(dx, dy)
        if (eyes < 1f) return false
        var roll = Math.toDegrees(atan2(dy, dx).toDouble()).toFloat()
        if (roll > 90f) roll -= 180f
        if (roll < -90f) roll += 180f
        val midX = (landmarks[0] + landmarks[2]) / 2
        val midY = (landmarks[1] + landmarks[3]) / 2
        // Distancia de la nariz a la mediatriz de los ojos (no solo en x: vale con la cabeza algo inclinada).
        val offset = abs((landmarks[4] - midX) * dx + (landmarks[5] - midY) * dy) / eyes
        return abs(roll) <= Config.FRONTAL_MAX_ROLL_DEG && offset <= Config.FRONTAL_MAX_NOSE_OFFSET * eyes
    }

    /** La zona "junto a la cara" (a su lado o por encima) donde cuenta una palma. */
    fun palmZone(face: Box): Box = Box(
        face.x - Config.PALM_ZONE_SIDE * face.w,
        face.y - Config.PALM_ZONE_ABOVE * face.h,
        face.w * (1 + 2 * Config.PALM_ZONE_SIDE),
        face.h * (1 + Config.PALM_ZONE_ABOVE + Config.PALM_ZONE_BELOW),
    )

    fun inZone(palm: Palm, face: Box): Boolean {
        val z = palmZone(face)
        return palm.x >= z.x && palm.x <= z.right && palm.y >= z.y && palm.y <= z.bottom
    }

    /**
     * A qué cara pertenece cada palma: a la única cuya zona la contiene. Si cae en la zona de dos o más caras,
     * es ambigua y no cuenta para ninguna (CLAUDE.md §5.4). Devuelve, por cara (índice), si tiene una palma.
     */
    fun palmOwners(palms: List<Palm>, faces: List<Box>): BooleanArray {
        val owned = BooleanArray(faces.size)
        for (palm in palms) {
            val near = faces.indices.filter { inZone(palm, faces[it]) }
            if (near.size == 1) owned[near[0]] = true
        }
        return owned
    }
}
