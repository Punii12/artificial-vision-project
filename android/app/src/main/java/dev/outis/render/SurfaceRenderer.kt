package dev.outis.render

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.Typeface
import android.view.SurfaceHolder
import androidx.core.graphics.withRotation
import dev.outis.geom.Geometry

/**
 * Pinta fotogramas YA ANONIMIZADOS en una SurfaceView. Es el único camino por el que
 * algo llega a la pantalla (principio 3). Se llama desde el hilo de análisis.
 */
class SurfaceRenderer(private val holder: SurfaceHolder) : SurfaceHolder.Callback {

    private val lock = Any()
    private var ready = false
    private val dst = Rect()
    private val imagePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = TEXT_SIZE_PX
        typeface = Typeface.MONOSPACE
        setShadowLayer(TEXT_SHADOW_PX, 0f, 0f, Color.BLACK)
    }
    private val trackPaint = boxPaint(Color.GREEN)
    private val nccPaint = boxPaint(Color.CYAN)
    private val platePaint = boxPaint(Color.MAGENTA)
    private val carPaint = boxPaint(CAR_COLOR)
    private val visiblePaint = boxPaint(Color.WHITE)
    private val lostPaint = boxPaint(LOST_COLOR)
    private val handPaint = boxPaint(Color.YELLOW)

    init {
        holder.addCallback(this)
    }

    override fun surfaceCreated(h: SurfaceHolder) = synchronized(lock) { ready = true }

    override fun surfaceChanged(h: SurfaceHolder, format: Int, width: Int, height: Int) = Unit

    // surfaceDestroyed no vuelve hasta que termine el dibujo en curso (mismo lock).
    override fun surfaceDestroyed(h: SurfaceHolder) = synchronized(lock) { ready = false }

    /**
     * `bmp` debe estar anonimizado (FrameBitmap). `overlay`: lo de "Depuración" (o null).
     *
     * `rotation`: giro horario del móvil (DeviceRotation) con el que se enderezó el fotograma. La interfaz
     * está fija en vertical, así que aquí se pinta girado al revés: quien sostiene el móvil lo ve derecho,
     * igual que un visor. El overlay se gira con él.
     */
    fun draw(bmp: Bitmap, overlay: DebugOverlay?, rotation: Int) {
        synchronized(lock) {
            if (!ready) return
            val canvas = holder.lockHardwareCanvas() ?: return
            try {
                canvas.drawColor(Color.BLACK)
                // Encaje del fotograma tal como se verá (con ancho y alto cambiados si el giro es de 90°).
                val quarter = rotation % HALF_TURN != 0
                val shownW = if (quarter) bmp.height else bmp.width
                val shownH = if (quarter) bmp.width else bmp.height
                val r = Geometry.fitCenter(shownW, shownH, canvas.width, canvas.height)
                // El bitmap sin girar, centrado en el mismo sitio; el lienzo gira alrededor de ese centro.
                val w = if (quarter) r.height else r.width
                val h = if (quarter) r.width else r.height
                val left = (r.left + r.right - w) / 2
                val top = (r.top + r.bottom - h) / 2
                dst.set(left, top, left + w, top + h)

                canvas.withRotation(-rotation.toFloat(), dst.exactCenterX(), dst.exactCenterY()) {
                    drawBitmap(bmp, null, dst, imagePaint)
                    if (overlay != null) drawOverlay(this, overlay, bmp.width, bmp.height)
                }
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
            val paint = when (b.state) {
                TrackState.DETECTED -> trackPaint
                TrackState.RELOCALIZED -> nccPaint
                TrackState.PREDICTED -> lostPaint
                TrackState.PLATE -> platePaint
                TrackState.CAR -> carPaint
                TrackState.VISIBLE -> visiblePaint
                TrackState.HAND -> handPaint
            }
            canvas.drawRect(left, top, dst.left + b.box.right * sx, dst.top + b.box.bottom * sy, paint)
            canvas.drawText(b.label, left + LABEL_INSET_PX, top + TEXT_SIZE_PX, textPaint)
        }
        canvas.restore()
        // Arriba a la izquierda del fotograma (no de la pantalla), para que gire con él y se lea derecho.
        overlay.lines.forEachIndexed { i, line ->
            canvas.drawText(line, dst.left + TEXT_MARGIN_PX, dst.top + TEXT_MARGIN_PX + (i + 1) * LINE_HEIGHT_PX, textPaint)
        }
    }

    private companion object {
        const val HALF_TURN = 180
        const val TEXT_SIZE_PX = 34f
        const val TEXT_SHADOW_PX = 4f
        const val TEXT_MARGIN_PX = 24f
        const val LINE_HEIGHT_PX = 42f
        const val BOX_STROKE_PX = 4f
        const val LABEL_INSET_PX = 8f
        const val LOST_COLOR = 0xFFFF9800.toInt()   // naranja
        const val CAR_COLOR = 0xFF4FA3FF.toInt()    // azul claro

        fun boxPaint(color: Int) = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.color = color
            style = Paint.Style.STROKE
            strokeWidth = BOX_STROKE_PX
        }
    }
}
