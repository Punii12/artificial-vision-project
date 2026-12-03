package dev.outis.consent

import dev.outis.Config
import dev.outis.geom.Box
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot

// Kotlin puro: se testea con JUnit en el PC.

/** El centro de una palma abierta, en px del fotograma. */
data class Palm(val x: Float, val y: Float)

/**
 * Una mano que ha visto MediaPipe: la caja de sus 21 puntos, el centro de la palma (la media de la muñeca y los
 * nudillos), su gesto más probable ("Open_Palm", "Closed_Fist", "None"…) y su puntuación. En px del fotograma.
 */
class Hand(val box: Box, val center: Palm, val gesture: String, val score: Float) {
    /** Una palma abierta que cuenta para el gesto: "Open_Palm" con puntuación ≥ PALM_MIN_SCORE. */
    val isOpenPalm: Boolean get() = gesture == OPEN_PALM && score >= Config.PALM_MIN_SCORE

    companion object {
        const val OPEN_PALM = "Open_Palm"
    }
}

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

    /** El rectángulo que rodea la zona "junto a la cara" (a su lado o por encima). La cara misma no cuenta: `inZone`. */
    fun palmZone(face: Box): Box = Box(
        face.x - Config.PALM_ZONE_SIDE * face.w,
        face.y - Config.PALM_ZONE_ABOVE * face.h,
        face.w * (1 + 2 * Config.PALM_ZONE_SIDE),
        face.h * (1 + Config.PALM_ZONE_ABOVE + Config.PALM_ZONE_BELOW),
    )

    /**
     * Si la palma tapa la cara: su centro cae en la caja de la cara, ampliada PALM_FACE_EXCLUSION por lado.
     * Taparse la cara con la mano es el gesto de "no me grabes", lo contrario del consentimiento.
     */
    fun overFace(palm: Palm, face: Box): Boolean {
        val f = face.expanded(Config.PALM_FACE_EXCLUSION)
        return palm.x >= f.x && palm.x <= f.right && palm.y >= f.y && palm.y <= f.bottom
    }

    /** Si la palma está junto a la cara: dentro de `palmZone`, pero sin tapar la cara. */
    fun inZone(palm: Palm, face: Box): Boolean {
        val z = palmZone(face)
        return palm.x >= z.x && palm.x <= z.right && palm.y >= z.y && palm.y <= z.bottom && !overFace(palm, face)
    }

    /**
     * A qué cara pertenece cada palma: a la única cuya zona la contiene. No cuenta para ninguna si cae en la zona
     * de dos o más caras (es ambigua, CLAUDE.md §5.4), ni si tapa alguna cara: una mano sobre la cara de una
     * persona no le da el consentimiento a la de al lado. Devuelve, por cara (índice), si tiene una palma.
     */
    fun palmOwners(palms: List<Palm>, faces: List<Box>): BooleanArray {
        val owned = BooleanArray(faces.size)
        for (palm in palms) {
            if (palmPlace(palm, faces) == PalmPlace.BESIDE_ONE) owned[faces.indexOfFirst { inZone(palm, it) }] = true
        }
        return owned
    }

    /** Dónde cae una palma respecto a las caras. Solo cuenta BESIDE_ONE: junto a una sola cara, sin tapar ninguna. */
    fun palmPlace(palm: Palm, faces: List<Box>): PalmPlace = when {
        faces.any { overFace(palm, it) } -> PalmPlace.OVER_FACE
        else -> when (faces.count { inZone(palm, it) }) {
            0 -> PalmPlace.AWAY
            1 -> PalmPlace.BESIDE_ONE
            else -> PalmPlace.AMBIGUOUS
        }
    }
}

enum class PalmPlace { BESIDE_ONE, OVER_FACE, AMBIGUOUS, AWAY }
