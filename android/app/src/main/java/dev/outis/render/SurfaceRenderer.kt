package dev.outis.render

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.Typeface
import android.view.SurfaceHolder
import dev.outis.geom.Geometry
import org.opencv.android.Utils
import org.opencv.core.Mat

/**
 * Pinta fotogramas YA ANONIMIZADOS en una SurfaceView. Es el único camino por el que
 * algo llega a la pantalla (principio 3). Se llama desde el hilo de análisis.
 */
class SurfaceRenderer(private val holder: SurfaceHolder) : SurfaceHolder.Callback {

    private val lock = Any()
    private var ready = false
    private var bitmap: Bitmap? = null
    private val dst = Rect()
    private val imagePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = TEXT_SIZE_PX
        typeface = Typeface.MONOSPACE
        setShadowLayer(TEXT_SHADOW_PX, 0f, 0f, Color.BLACK)
    }
    private val trackPaint = boxPaint(Color.GREEN)
    private val lostPaint = boxPaint(LOST_COLOR)

    init {
        holder.addCallback(this)
    }

    override fun surfaceCreated(h: SurfaceHolder) = synchronized(lock) { ready = true }

    override fun surfaceChanged(h: SurfaceHolder, format: Int, width: Int, height: Int) = Unit

    // surfaceDestroyed no vuelve hasta que termine el dibujo en curso (mismo lock).
    override fun surfaceDestroyed(h: SurfaceHolder) = synchronized(lock) { ready = false }

    /** `rgba` debe estar anonimizado. `overlay`: lo de "Depuración" (o null). */
    fun draw(rgba: Mat, overlay: DebugOverlay?) {
        val bmp = bitmapFor(rgba.cols(), rgba.rows())
        Utils.matToBitmap(rgba, bmp)
        synchronized(lock) {
            if (!ready) return
            val canvas = holder.lockHardwareCanvas() ?: return
            try {
                canvas.drawColor(Color.BLACK)
                val r = Geometry.fitCenter(bmp.width, bmp.height, canvas.width, canvas.height)
                dst.set(r.left, r.top, r.right, r.bottom)
                canvas.drawBitmap(bmp, null, dst, imagePaint)
                if (overlay != null) drawOverlay(canvas, overlay, bmp.width, bmp.height)
            } finally {
                holder.unlockCanvasAndPost(canvas)
            }
        }
    }

    /** Cajas de los tracks (lo que se está tapando) y líneas de texto, sobre el lienzo, nunca sobre el fotograma. */
    private fun drawOverlay(canvas: Canvas, overlay: DebugOverlay, imageW: Int, imageH: Int) {
        val sx = dst.width().toFloat() / imageW
        val sy = dst.height().toFloat() / imageH
        canvas.save()
        canvas.clipRect(dst)
        for (b in overlay.boxes) {
            val left = dst.left + b.box.x * sx
            val top = dst.top + b.box.y * sy
            canvas.drawRect(left, top, dst.left + b.box.right * sx, dst.top + b.box.bottom * sy, if (b.lost) lostPaint else trackPaint)
            canvas.drawText(b.label, left + LABEL_INSET_PX, top + TEXT_SIZE_PX, textPaint)
        }
        canvas.restore()
        overlay.lines.forEachIndexed { i, line ->
            canvas.drawText(line, TEXT_MARGIN_PX, TEXT_MARGIN_PX + (i + 1) * LINE_HEIGHT_PX, textPaint)
        }
    }

    private fun bitmapFor(w: Int, h: Int): Bitmap {
        val current = bitmap
        if (current != null && current.width == w && current.height == h) return current
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).also { bitmap = it }
    }

    private companion object {
        const val TEXT_SIZE_PX = 34f
        const val TEXT_SHADOW_PX = 4f
        const val TEXT_MARGIN_PX = 24f
        const val LINE_HEIGHT_PX = 42f
        const val BOX_STROKE_PX = 4f
        const val LABEL_INSET_PX = 8f
        const val LOST_COLOR = 0xFFFF9800.toInt()   // naranja

        fun boxPaint(color: Int) = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.color = color
            style = Paint.Style.STROKE
            strokeWidth = BOX_STROKE_PX
        }
    }
}
