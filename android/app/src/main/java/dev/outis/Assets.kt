package dev.outis

import android.content.Context
import java.io.File

object Assets {

    /**
     * Copia un asset a filesDir y devuelve el fichero. Hace falta porque OpenCV carga los modelos
     * desde una ruta. Se copia siempre (es pequeño), así una versión nueva de la app nunca usa un modelo viejo.
     */
    fun copyToFiles(context: Context, name: String): File {
        val out = File(context.filesDir, name)
        out.parentFile?.mkdirs()   // para los que van en subcarpetas, como cascades/
        context.assets.open(name).use { input ->
            out.outputStream().use { input.copyTo(it) }
        }
        return out
    }
}
