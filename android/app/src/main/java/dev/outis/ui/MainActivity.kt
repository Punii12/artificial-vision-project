package dev.outis.ui

import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import dev.outis.R
import dev.outis.databinding.ActivityMainBinding
import org.opencv.android.OpenCVLoader
import org.opencv.core.Core

class MainActivity : ComponentActivity() {

    private lateinit var binding: ActivityMainBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Core.VERSION llama a código nativo: solo se puede leer después de cargar OpenCV.
        binding.status.text = if (OpenCVLoader.initLocal()) {
            Log.i(TAG, "OpenCV ${Core.VERSION} cargado")
            getString(R.string.opencv_loaded, Core.VERSION)
        } else {
            Log.e(TAG, "No se pudo cargar OpenCV")
            getString(R.string.opencv_failed)
        }
    }

    private companion object {
        const val TAG = "Outis"
    }
}
