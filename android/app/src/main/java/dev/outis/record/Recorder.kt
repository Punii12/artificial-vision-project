package dev.outis.record

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.media.MediaRecorder
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import android.util.Log
import android.view.Surface
import androidx.annotation.RequiresApi
import dev.outis.Config
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Graba el resultado (ARCHITECTURE §3.6). Los fotogramas YA ANONIMIZADOS se pintan con EGL
 * (EglFrameWriter) en la Surface de un MediaRecorder (VideoSource.SURFACE), que los codifica en H.264
 * dentro de un MP4 guardado en MediaStore, en Movies/Outis.
 *
 * Es el único camino por el que algo de la cámara llega a disco, y solo recibe el mismo bitmap que va
 * a la pantalla (principios 3 y 4): no se usa VideoCapture de CameraX, no hay audio y el overlay de
 * depuración no se pinta aquí.
 *
 * Uso desde un solo hilo (el de análisis): así pintar, empezar y parar nunca se pisan.
 * Necesita Android 10 (API 29) para guardar en MediaStore sin pedir permisos (`isSupported`).
 *
 * `onError`: el codificador ha fallado a mitad de grabación. Llega en el hilo principal; quien lo reciba
 * debe llamar a `stop` desde el hilo de análisis.
 */
class Recorder(private val context: Context, private val onError: () -> Unit) {

    private var recorder: MediaRecorder? = null
    private var surface: Surface? = null
    private var writer: EglFrameWriter? = null
    private var file: ParcelFileDescriptor? = null
    private var uri: Uri? = null
    private var frames = 0

    val isRecording: Boolean get() = recorder != null

    /** Empieza un vídeo de `width`×`height` (se redondea a par, como piden los codificadores). Lanza si no puede. */
    fun start(width: Int, height: Int) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) throw UnsupportedOperationException("Grabar necesita Android 10")
        check(!isRecording) { "Ya se está grabando" }
        val newUri = newEntry()
        uri = newUri
        try {
            // "rw": el escritor de MP4 vuelve atrás al final para escribir el índice.
            val fd = context.contentResolver.openFileDescriptor(newUri, "rw")
                ?: throw IOException("No se pudo abrir el vídeo")
            file = fd
            val r = newMediaRecorder()
            recorder = r
            r.setOnErrorListener { _, what, extra ->
                Log.e(TAG, "MediaRecorder: error $what ($extra)")
                onError()
            }
            r.setVideoSource(MediaRecorder.VideoSource.SURFACE)
            r.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
            r.setVideoEncoder(MediaRecorder.VideoEncoder.H264)
            r.setVideoSize(width and EVEN, height and EVEN)
            r.setVideoFrameRate(Config.RECORD_FRAME_RATE)
            r.setVideoEncodingBitRate(Config.RECORD_BIT_RATE)
            r.setOutputFile(fd.fileDescriptor)
            r.prepare()
            val s = r.surface
            surface = s
            // Con EGL, no con lockHardwareCanvas: ver EglFrameWriter (en el POCO, el Canvas tumba el codificador).
            writer = EglFrameWriter(s)
            r.start()
            frames = 0
        } catch (e: Exception) {
            release()
            discard()
            throw e
        }
    }

    /** Pinta un fotograma YA ANONIMIZADO en el vídeo. No hace nada si no se está grabando. */
    fun draw(frame: Bitmap) {
        val w = writer ?: return
        // Marca de tiempo = ahora: el vídeo sale al ritmo real del pipeline. Si el fotograma cambia de
        // tamaño a mitad de grabación (otra cámara), se encaja centrado y sin deformarlo.
        w.draw(frame, System.nanoTime())
        frames++
    }

    /**
     * Para y guarda. Devuelve la Uri del vídeo, o null si no había nada que guardar o ha fallado
     * (en ese caso se borra la entrada de MediaStore).
     */
    fun stop(): Uri? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return null   // nunca ha podido empezar
        val r = recorder ?: return null
        var ok = frames > 0
        try {
            r.stop()
        } catch (e: RuntimeException) {
            // MediaRecorder.stop lanza si no ha llegado ningún fotograma válido.
            Log.e(TAG, "MediaRecorder.stop", e)
            ok = false
        }
        release()
        val saved = uri
        if (!ok || saved == null) {
            discard()
            return null
        }
        uri = null
        val values = ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }
        context.contentResolver.update(saved, values, null, null)   // ya aparece en la galería
        return saved
    }

    /** Crea la entrada del vídeo en Movies/Outis, aún oculta (IS_PENDING). */
    @RequiresApi(Build.VERSION_CODES.Q)
    private fun newEntry(): Uri {
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, "outis_${STAMP.format(Date())}.mp4")
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/${Config.RECORD_FOLDER}")
            // Mientras se graba, el vídeo no aparece en la galería. Si la app muere a medias, Android lo borra solo.
            put(MediaStore.Video.Media.IS_PENDING, 1)
        }
        val collection = MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        return context.contentResolver.insert(collection, values) ?: throw IOException("MediaStore no ha creado el vídeo")
    }

    private fun release() {
        try {
            writer?.release()
        } catch (e: RuntimeException) {
            Log.w(TAG, "Liberando EGL", e)
        }
        writer = null
        recorder?.release()
        recorder = null
        surface?.release()
        surface = null
        try {
            file?.close()
        } catch (e: IOException) {
            Log.w(TAG, "Cerrando el vídeo", e)
        }
        file = null
    }

    /** Borra el vídeo a medias de MediaStore. */
    private fun discard() {
        val u = uri ?: return
        uri = null
        try {
            context.contentResolver.delete(u, null, null)
        } catch (e: Exception) {
            Log.w(TAG, "No se pudo borrar $u", e)
        }
    }

    private fun newMediaRecorder(): MediaRecorder =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) MediaRecorder(context)
        else @Suppress("DEPRECATION") MediaRecorder()

    companion object {
        /** Grabar necesita Android 10 (API 29): MediaStore con RELATIVE_PATH e IS_PENDING, sin permisos. */
        val isSupported: Boolean get() = Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q

        private const val TAG = "Outis"
        private const val EVEN = -2   // máscara ...11110: redondea hacia abajo a par
        private val STAMP = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)
    }
}
