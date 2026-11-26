package dev.outis

/**
 * Parámetros de la app. Nada de números mágicos fuera de aquí.
 *
 * Si un parámetro también existe en lab/anon/config.py, se llama igual y vale lo mismo
 * (lo comprueba lab/tests/test_entorno.py).
 */
object Config {

    // --- Cámara ---

    /** Resolución pedida a CameraX, en la orientación del sensor (apaisada). En vertical llega como 480×640. */
    const val CAPTURE_WIDTH = 640
    const val CAPTURE_HEIGHT = 480

    // --- Detección de caras (YuNet) ---

    const val YUNET_ASSET = "yunet.onnx"

    /**
     * Lado largo de la imagen que ve el detector. Las cajas se reescalan al fotograma completo.
     * 640 = el fotograma entero sin reducir. En el POCO X5 Pro (2026-11-26): 640 → 24 fps,
     * 480 → 30 fps, 320 → pierde muchas caras lejanas. Se elige 640 porque el recall manda (principio 2).
     */
    const val DETECT_LONG_SIDE = 640

    /** Valores que ofrece el control de depuración para DETECT_LONG_SIDE. */
    val DETECT_LONG_SIDE_OPTIONS = intArrayOf(240, 320, 480, 640)

    /** Bajo a propósito: el recall manda (principio 2). Los ejemplos de OpenCV usan 0,9. */
    const val YUNET_SCORE_THRESHOLD = 0.5f
    const val YUNET_NMS_THRESHOLD = 0.3f
    const val YUNET_TOP_K = 5000

    // --- Tracker v1 (ARCHITECTURE §2 y §3.5) ---

    /** IoU mínimo para asociar una detección a un track. Por debajo, la detección abre un track nuevo. */
    const val TRACK_IOU_MIN = 0.3f

    /**
     * Fotogramas seguidos que un track puede pasar sin detección y seguir tapado. Al siguiente se borra.
     * Se cuentan fotogramas procesados, no tiempo: 5 ≈ 0,2 s a 24 fps (si baja el ritmo, el track dura
     * más tiempo, que es el lado seguro). Basta para que YuNet vuelva a encontrar la cara.
     * Antes eran 15 con un margen que crecía en cada fotograma: de cerca acababa tapando casi toda la pantalla.
     */
    const val TRACK_MAX_AGE = 5

    /**
     * Mientras un track está perdido, su caja sigue moviéndose a la velocidad estimada de la cara,
     * sin cambiar de tamaño. Esa velocidad (px por fotograma) es una media exponencial de lo que se ha
     * desplazado la caja entre detecciones; este es el peso de la medida nueva. Con 1 se usaría solo la
     * última medida, que sigue antes a la cara pero tiembla con el ruido de YuNet; con valores más bajos,
     * la velocidad es más suave pero tarda más en ajustarse.
     */
    const val TRACK_VELOCITY_SMOOTHING = 0.5f

    // --- Anonimización ---

    /**
     * Cada lado de la caja crece esta fracción de su tamaño antes de pixelar (0,15 → 1,3× de ancho y de alto).
     * Con 0,25 (1,5×), una cara cercana dejaba tapado casi todo el ancho de la pantalla.
     */
    const val ANON_MARGIN = 0.15f

    /** Bloques en el lado largo de la zona pixelada. Pocos, para que sea irreversible (principio 5). */
    const val PIXELATE_BLOCKS = 8
}
