package dev.outis.consent

import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.io.IOException

/**
 * La lista blanca en el almacenamiento interno de la app (principio 6): un solo fichero, que solo la app puede
 * leer y que no sale del móvil en las copias de seguridad (allowBackup="false"). Solo firmas, nunca fotos.
 *
 * Se escribe de forma atómica (a un temporal, y luego se renombra): si la app muere a mitad, queda la versión
 * anterior entera. Si el fichero está dañado, se empieza con la lista vacía: así no se destapa a nadie.
 *
 * `current` se lee desde el hilo de análisis; `add` y `remove`, desde la interfaz.
 */
class WhitelistStore(private val file: File) {

    @Volatile
    var current: Whitelist = load()
        private set

    @Synchronized
    fun add(name: String, embeddings: List<FloatArray>, nowMs: Long): Person {
        val next = current.add(name, embeddings, nowMs)
        save(next)
        current = next
        return next.people.last()
    }

    @Synchronized
    fun remove(personId: Int) {
        val next = current.remove(personId)
        save(next)
        current = next
    }

    private fun load(): Whitelist {
        if (!file.isFile) return Whitelist()
        return try {
            file.inputStream().buffered().use { Whitelist.read(it) }
        } catch (e: IOException) {
            Log.e(TAG, "Lista blanca dañada: se empieza vacía", e)
            Whitelist()
        }
    }

    private fun save(list: Whitelist) {
        val tmp = File(file.parentFile, file.name + ".tmp")
        FileOutputStream(tmp).use { out ->
            list.write(out.buffered())   // termina con flush(): todo llega al fichero
            out.fd.sync()                // y al disco, antes de renombrar
        }
        if (!tmp.renameTo(file)) {
            tmp.delete()
            throw IOException("No se pudo guardar la lista blanca")
        }
    }

    private companion object {
        const val TAG = "Outis"
    }
}
