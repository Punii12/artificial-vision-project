package dev.outis.record

import android.graphics.Bitmap
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.opengl.GLUtils
import android.view.Surface
import dev.outis.geom.Geometry
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Pinta Bitmaps en la Surface de entrada de un codificador con EGL + OpenGL ES 2 (ARCHITECTURE §3.6).
 *
 * Por qué no `Surface.lockHardwareCanvas`: el Canvas por hardware (hwui) activa las marcas de tiempo de
 * los fotogramas en la Surface, y en el POCO X5 Pro esa consulta tumba el codificador H.264 del fabricante
 * (media.codec, SIGBUS en getFrameTimestamps); la app se cierra con DEAD_OBJECT. EGL directo no la hace.
 * `lockCanvas` (por software) tampoco vale: la documentación de MediaCodec dice que puede fallar.
 *
 * El contexto EGL queda ligado al hilo que crea el objeto: crear, pintar y liberar, siempre desde el
 * mismo hilo (el de análisis).
 */
class EglFrameWriter(surface: Surface) {

    private val display: EGLDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
    private var context: EGLContext = EGL14.EGL_NO_CONTEXT
    private var eglSurface: EGLSurface = EGL14.EGL_NO_SURFACE
    private var surfaceW = 0
    private var surfaceH = 0

    private var program = 0
    private var aPos = 0
    private var aTex = 0
    private var texture = 0
    private var texW = -1
    private var texH = -1

    /** Dos triángulos que cubren el viewport: x, y, s, t. La fila 0 del bitmap (arriba) es t = 0. */
    private val quad: FloatBuffer = ByteBuffer.allocateDirect(QUAD.size * Float.SIZE_BYTES)
        .order(ByteOrder.nativeOrder()).asFloatBuffer().apply { put(QUAD).position(0) }

    init {
        check(display != EGL14.EGL_NO_DISPLAY) { "eglGetDisplay" }
        val version = IntArray(2)
        checkEgl(EGL14.eglInitialize(display, version, 0, version, 1), "eglInitialize")
        try {
            setUp(surface)
        } catch (e: RuntimeException) {
            release()   // lo que se haya creado hasta el fallo
            throw e
        }
    }

    private fun setUp(surface: Surface) {

        val configAttribs = intArrayOf(
            EGL14.EGL_RED_SIZE, 8,
            EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8,
            EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
            EGLExt.EGL_RECORDABLE_ANDROID, 1,   // el codificador puede leer los búferes
            EGL14.EGL_NONE,
        )
        val configs = arrayOfNulls<EGLConfig>(1)
        val count = IntArray(1)
        checkEgl(
            EGL14.eglChooseConfig(display, configAttribs, 0, configs, 0, 1, count, 0) && count[0] > 0,
            "eglChooseConfig",
        )
        val config = configs[0]

        val contextAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE)
        context = EGL14.eglCreateContext(display, config, EGL14.EGL_NO_CONTEXT, contextAttribs, 0)
        checkEgl(context != EGL14.EGL_NO_CONTEXT, "eglCreateContext")

        // Sin EGL_TIMESTAMPS_ANDROID: justo lo que tumba el codificador del POCO.
        eglSurface = EGL14.eglCreateWindowSurface(display, config, surface, intArrayOf(EGL14.EGL_NONE), 0)
        checkEgl(eglSurface != EGL14.EGL_NO_SURFACE, "eglCreateWindowSurface")
        makeCurrent()

        val size = IntArray(1)
        EGL14.eglQuerySurface(display, eglSurface, EGL14.EGL_WIDTH, size, 0)
        surfaceW = size[0]
        EGL14.eglQuerySurface(display, eglSurface, EGL14.EGL_HEIGHT, size, 0)
        surfaceH = size[0]

        program = linkProgram(VERTEX_SHADER, FRAGMENT_SHADER)
        aPos = GLES20.glGetAttribLocation(program, "aPos")
        aTex = GLES20.glGetAttribLocation(program, "aTex")

        val ids = IntArray(1)
        GLES20.glGenTextures(1, ids, 0)
        texture = ids[0]
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture)
        // Texturas de tamaño no potencia de 2 en GLES 2: sin mipmaps y con CLAMP_TO_EDGE.
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        checkGl("init")
    }

    /**
     * Pinta `frame` (YA ANONIMIZADO) centrado y sin deformar, y lo entrega al codificador con la marca
     * de tiempo `timestampNs` (reloj de System.nanoTime). Lanza si algo falla.
     */
    fun draw(frame: Bitmap, timestampNs: Long) {
        makeCurrent()

        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture)
        if (frame.width == texW && frame.height == texH) {
            GLUtils.texSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, frame)
        } else {
            GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, frame, 0)
            texW = frame.width
            texH = frame.height
        }

        GLES20.glViewport(0, 0, surfaceW, surfaceH)
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)

        // Mismo encaje que en la pantalla. GL cuenta y desde abajo.
        val r = Geometry.fitCenter(frame.width, frame.height, surfaceW, surfaceH)
        GLES20.glViewport(r.left, surfaceH - r.bottom, r.width, r.height)

        GLES20.glUseProgram(program)
        quad.position(0)
        GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, STRIDE, quad)
        GLES20.glEnableVertexAttribArray(aPos)
        quad.position(2)
        GLES20.glVertexAttribPointer(aTex, 2, GLES20.GL_FLOAT, false, STRIDE, quad)
        GLES20.glEnableVertexAttribArray(aTex)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        checkGl("draw")

        EGLExt.eglPresentationTimeANDROID(display, eglSurface, timestampNs)
        checkEgl(EGL14.eglSwapBuffers(display, eglSurface), "eglSwapBuffers")
    }

    /** Libera EGL. Llamar desde el mismo hilo que lo creó. */
    fun release() {
        EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
        if (eglSurface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, eglSurface)
        // Con el contexto se van el programa y la textura.
        if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
        eglSurface = EGL14.EGL_NO_SURFACE
        context = EGL14.EGL_NO_CONTEXT
        EGL14.eglReleaseThread()
        EGL14.eglTerminate(display)
    }

    private fun makeCurrent() =
        checkEgl(EGL14.eglMakeCurrent(display, eglSurface, eglSurface, context), "eglMakeCurrent")

    private companion object {
        val QUAD = floatArrayOf(
            -1f, -1f, 0f, 1f,
            1f, -1f, 1f, 1f,
            -1f, 1f, 0f, 0f,
            1f, 1f, 1f, 0f,
        )
        const val STRIDE = 4 * Float.SIZE_BYTES

        const val VERTEX_SHADER = """
            attribute vec2 aPos;
            attribute vec2 aTex;
            varying vec2 vTex;
            void main() {
                gl_Position = vec4(aPos, 0.0, 1.0);
                vTex = aTex;
            }
        """

        const val FRAGMENT_SHADER = """
            precision mediump float;
            uniform sampler2D uTex;
            varying vec2 vTex;
            void main() {
                gl_FragColor = texture2D(uTex, vTex);
            }
        """

        fun checkEgl(ok: Boolean, what: String) {
            if (!ok) throw IllegalStateException("$what: error EGL 0x${Integer.toHexString(EGL14.eglGetError())}")
        }

        fun checkGl(what: String) {
            val error = GLES20.glGetError()
            if (error != GLES20.GL_NO_ERROR) throw IllegalStateException("$what: error GL 0x${Integer.toHexString(error)}")
        }

        fun compileShader(type: Int, source: String): Int {
            val shader = GLES20.glCreateShader(type)
            GLES20.glShaderSource(shader, source)
            GLES20.glCompileShader(shader)
            val status = IntArray(1)
            GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0)
            if (status[0] == 0) {
                val log = GLES20.glGetShaderInfoLog(shader)
                GLES20.glDeleteShader(shader)
                throw IllegalStateException("Shader: $log")
            }
            return shader
        }

        fun linkProgram(vertex: String, fragment: String): Int {
            val program = GLES20.glCreateProgram()
            GLES20.glAttachShader(program, compileShader(GLES20.GL_VERTEX_SHADER, vertex))
            GLES20.glAttachShader(program, compileShader(GLES20.GL_FRAGMENT_SHADER, fragment))
            GLES20.glLinkProgram(program)
            val status = IntArray(1)
            GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, status, 0)
            if (status[0] == 0) throw IllegalStateException("Programa: ${GLES20.glGetProgramInfoLog(program)}")
            return program
        }
    }
}
