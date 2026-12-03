plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "dev.outis"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "dev.outis"
        minSdk = 28   // MediaPipe tasks-vision 1.3 (gesto de consentimiento) lo exige; antes, 26
        targetSdk = 37
        versionCode = 1
        versionName = "0.0.1"

        ndk {
            // El POCO X5 Pro es arm64; así la APK no lleva las librerías nativas de OpenCV para otras ABI.
            abiFilters += "arm64-v8a"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        viewBinding = true
    }

    androidResources {
        // MediaPipe lee el modelo de gestos directamente de assets: sin comprimir, para poder mapearlo en memoria.
        noCompress += "task"
    }
}

dependencies {
    implementation(libs.androidx.activity.ktx)
    implementation(libs.androidx.core.ktx)

    implementation(libs.androidx.camera.core)
    implementation(libs.androidx.camera.camera2)
    implementation(libs.androidx.camera.lifecycle)

    implementation(libs.opencv)
    implementation(libs.mediapipe.tasks.vision)

    testImplementation(libs.junit)
}
