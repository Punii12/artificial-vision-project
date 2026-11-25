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

    // --- Anonimización ---

    /** Cada lado de la caja crece esta fracción de su tamaño antes de pixelar (0,25 → 1,5× de ancho y de alto). */
    const val ANON_MARGIN = 0.25f

    /** Bloques en el lado largo de la zona pixelada. Pocos, para que sea irreversible (principio 5). */
    const val PIXELATE_BLOCKS = 8
}
