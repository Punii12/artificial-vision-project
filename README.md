# Outis

**Outis** (Οὖτις, "Nadie") es una app Android que anonimiza en tiempo real las caras que capta la cámara del móvil: toda cara detectada se pixela antes de llegar a la pantalla.

Es un proyecto personal. Por defecto usa un detector moderno (**YuNet**, una CNN accesible desde OpenCV). Los métodos clásicos de visión por computador (Viola-Jones, HOG+SVM, NCC, ORB+RANSAC…) se implementan desde cero en `lab/` para aprender y compararlos con YuNet.

Cómo funciona:
- **Tapa por defecto.** Ante la duda, se pixela.
- **La pantalla solo muestra fotogramas ya procesados.** Si un fotograma falla, no se muestra.
- **El vídeo original nunca se guarda.** Lo que se graba es lo mismo que se ve en pantalla, ya anonimizado.
- **Pixelado con pocos bloques**, para que no se pueda revertir.

El plan y el estado de cada hito están en [`docs/TASKS.md`](docs/TASKS.md). El diseño, en [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Estructura

```
android/   la app (Kotlin, CameraX, OpenCV 4.14)
lab/       Python: métodos clásicos implementados a mano, entrenamiento, pruebas en el PC
docs/      plan de trabajo y arquitectura
data/      vídeos e imágenes reales (fuera de git)
models/    modelos entrenados por nosotros (fuera de git)
```

---

## La app (`android/`)

### Requisitos

- **Android Studio reciente** (el proyecto usa AGP 9.5 y Gradle 9.9, que necesitan JDK 17 o superior; Android Studio ya trae uno).
- **Android SDK 37.**
- **Un móvil arm64 con Android 8.0 o superior** (minSdk 26). Se prueba en un POCO X5 Pro 5G.

### Ejecutar desde Android Studio

1. *File → Open* → la carpeta `android/` (no la raíz del repo).
2. En el móvil, activa las opciones de desarrollador y, dentro, **Depuración USB**. En Xiaomi/POCO, activa también **Instalar vía USB**.
3. Conecta el móvil por USB y pulsa *Run*.

Dentro de la app:
- **Cambiar cámara** alterna entre la trasera y la frontal.
- **Grabar** guarda en `Movies/Outis` un MP4 sin audio con lo mismo que se ve en pantalla, ya pixelado. Mientras graba, arriba aparece un cronómetro rojo. Necesita Android 10 o superior; en versiones anteriores el botón no aparece.
- **Depuración** muestra los fps y el tiempo de cada etapa, y abre un panel para cambiar el umbral de YuNet, la resolución de detección, el detector y el tracker.
	- Detector: YuNet o el modo clásico (Viola-Jones con cascadas Haar). El modo clásico es una demostración y deja escapar más caras; mientras está activo, arriba aparece un aviso.
	- Tracker, con dos opciones independientes, las dos apagadas por defecto:
		- **NCC (v2)** intenta volver a encontrar las caras que YuNet pierde. Es experimental: cuando la cara desaparece, a veces sigue a otros objetos.
		- **Movimiento de cámara (v3)** estima con ORB + RANSAC cómo se mueve la cámara y lo descuenta al predecir dónde está una cara perdida.
	- Sobre la imagen, dibuja lo que se está tapando con el número de cada track:
		- verde: la cara se ha detectado en ese fotograma;
		- cian: YuNet la ha perdido, pero la NCC la ha encontrado;
		- naranja: no la encuentra ninguno de los dos y se sigue tapando por si acaso, en la posición predicha.

### Compilar desde la terminal

Gradle necesita JDK 17 o superior. Si tu `JAVA_HOME` apunta a otro JDK, usa el que trae Android Studio, sin cambiar la configuración del sistema. Con Android Studio instalado para el usuario, está en `%LOCALAPPDATA%\Programs\Android Studio\jbr`. En PowerShell el cambio dura hasta que cierres esa terminal; en Git Bash, solo ese comando.

PowerShell:

```powershell
cd android
$env:JAVA_HOME = "$env:LOCALAPPDATA\Programs\Android Studio\jbr"
.\gradlew.bat testDebugUnitTest assembleDebug
```

Git Bash:

```bash
cd android
JAVA_HOME="$LOCALAPPDATA/Programs/Android Studio/jbr" ./gradlew testDebugUnitTest assembleDebug
```

- La APK queda en `android/app/build/outputs/apk/debug/app-debug.apk`.
- Para instalarla con el móvil conectado: `adb install -r` seguido de esa ruta. `adb` está en `platform-tools` del SDK.
- Si compilas sin haber abierto nunca el proyecto en Android Studio, crea `android/local.properties` con la ruta del SDK. Por ejemplo: `sdk.dir=C\:/Users/<usuario>/AppData/Local/Android/Sdk`.

---

## Python (`lab/`)

Python no se compila: se ejecuta directamente. El proyecto usa un **entorno virtual** (`.venv/`), una carpeta con su propio Python 3.13 y sus librerías, separada del resto del PC.

### Crear el entorno (una vez por PC o por clon del repo)

Desde la raíz del repo:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r lab\requirements.txt
.venv\Scripts\nbstripout --install      # git guardará los notebooks sin sus salidas (pueden contener caras)
```

### Usarlo

```powershell
.\.venv\Scripts\Activate.ps1            # el prompt pasa a empezar por (.venv)

python -m pytest                                    # tests de lab/
python lab\explore\yunet_webcam.py                  # YuNet con la webcam
python lab\explore\yunet_webcam.py C:\ruta\video.mp4    # o con un vídeo

deactivate                              # salir del entorno
```

En el script de la webcam:

| Tecla | Acción |
|---|---|
| `+` / `-` | Cambiar el umbral |
| `d` | Cambiar la resolución de detección |
| `b` | Mostrar cajas, puntos y puntuaciones (sobre la imagen ya pixelada) |
| `q` | Salir |

El script usa el mismo modelo y los mismos parámetros que la app.

**Otras formas de usarlo:**
- **Sin activar el entorno:** pon la ruta delante, por ejemplo `.venv\Scripts\python -m pytest`.
- **En Git Bash:** se activa con `source .venv/Scripts/activate`.
- **En VS Code:** `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`. Las terminales nuevas lo activan solas y los notebooks lo usan como kernel.
- **Para añadir una librería:** ponla en `lab/requirements.txt` y ejecuta `python -m pip install -r lab\requirements.txt` con el entorno activado.

Si PowerShell no deja ejecutar `Activate.ps1`, ejecuta una sola vez:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**OpenCV tiene que ser la misma versión en la app y en `lab/`**: 4.14 en `android/gradle/libs.versions.toml` y en `lab/requirements.txt`. Un test lo comprueba. No se usa la 5.x porque en ella las cascadas Haar y el HOG salieron del módulo principal.

---

## Datos y privacidad

- `data/` y `models/` no van a git, ni tampoco ningún vídeo o imagen con caras o matrículas reales.
- Los tests usan solo imágenes sintéticas.
- Modelos de terceros incluidos, en `android/app/src/main/assets/`:
	- **YuNet** (`face_detection_yunet_2023mar.onnx`, de [opencv_zoo](https://github.com/opencv/opencv_zoo), licencia MIT);
	- **cascadas Haar** de OpenCV (`cascades/haarcascade_frontalface_default.xml` y `haarcascade_profileface.xml`, licencia Intel tipo BSD dentro del XML).
- `lab/tests/test_haar.py` tiene un test opcional con caras reales: pon imágenes en `data/caras/` (fuera de git) y comprobará que el Viola-Jones en NumPy da lo mismo que OpenCV.
