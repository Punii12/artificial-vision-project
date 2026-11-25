// Fichero de nivel superior: los plugins se declaran aquí y se aplican en los módulos.
plugins {
    alias(libs.plugins.android.application) apply false
    // AGP 9 compila Kotlin por sí mismo ("built-in Kotlin"); declarar KGP aquí solo fija su versión.
    alias(libs.plugins.kotlin.android) apply false
}
