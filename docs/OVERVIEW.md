# Outis: cómo funciona (notas para explicarlo)

**La idea:** cada fotograma de la cámara pasa por nuestro código **antes** de verse. Se buscan caras y matrículas, se pixelan, y solo entonces se muestra y se graba. El fotograma original nunca se ve ni se guarda.

**El recorrido de un fotograma:**

```
cámara → detectar caras → seguir caras → detectar matrículas → ¿consentimiento? → pixelar → pantalla / vídeo
```

---

## 1. Cámara

- La cámara no pinta en pantalla directamente: nos da cada fotograma (480×640) para procesarlo.
- Si el móvil está en horizontal, se endereza el fotograma, para que las caras lleguen derechas al detector.

## 2. Detectar caras: YuNet

- Es una **red neuronal convolucional** muy pequeña (230 KB), ya entrenada con miles de fotos de caras. No la entrenamos nosotros.
- **Idea clave:** divide la imagen en una **rejilla de celdas**, a tres tamaños: celdas pequeñas para las caras lejanas y grandes para las cercanas. En cada celda, la red dice:
	- la probabilidad de que ahí esté el centro de una cara;
	- el tamaño de su caja;
	- 5 puntos de la cara: los ojos, la nariz y las comisuras de la boca.
- Nos quedamos con las celdas con probabilidad ≥ 0,5. Si varias cajas marcan la misma cara, nos quedamos con la mejor (**NMS**).
- **No compara con caras guardadas:** al entrenarla, aprendió qué patrones de píxeles forman una cara.
- Tarda ~60 ms en el móvil, demasiado para pasarla en todos los fotogramas. Por eso se ejecuta **1 de cada 3**.

## 3. Seguir las caras entre detecciones

- **Flujo óptico (Lucas-Kanade):**
	- en cada cara se eligen unos 20 puntos con textura (esquinas);
	- en el fotograma siguiente se busca adónde se ha movido cada uno, suponiendo que su brillo no cambia;
	- la caja se mueve lo que se mueven sus puntos. Se usa la mediana, para ignorar los que fallan.
	
	Es mucho más barato que YuNet, y por eso se usa entre medias.
- **Tracker:** decide que una detección nueva es la misma cara que ya seguíamos, según cuánto se solapan las dos cajas (**IoU**).
- **Ante la duda, se tapa:**
	- si se pierde una cara, se sigue tapando un rato donde se prevé que esté;
	- si el flujo falla, se vuelve a pasar YuNet enseguida.

## 4. Detectar matrículas: una CNN nuestra

- Los métodos clásicos no llegaban. Los bordes con Sobel, el umbral de Otsu y la morfología solo encontraban la mitad de las matrículas, y el HOG+SVM daba muchos falsos positivos. Así que **entrenamos una red propia**.
- Funciona como YuNet: una rejilla, y en cada celda "aquí hay el centro de una matrícula, y mide tanto" (técnica **CenterNet**). Hace lo mismo con los vehículos.
- La base es **MobileNetV3**, una red ya entrenada para reconocer objetos en general. Encima le añadimos esas salidas y la entrenamos con:
	- matrículas españolas (el dataset UC3M-LP);
	- fotos sin coches, para que no confunda el texto o un teclado con una matrícula.
- Una matrícula **solo cuenta si está dentro de un vehículo** (o si la red está muy segura). Así salen muchos menos falsos positivos.
- Tarda ~150–200 ms, así que va en **otro hilo** y no frena el vídeo. Entre una búsqueda y la siguiente, las matrículas se mueven con flujo óptico, igual que las caras.

## 5. Consentimiento (opcional)

Por defecto se tapa a todo el mundo. Cada cara que sigue el tracker tiene un estado: **`ANON`** (tapada) o **`VISIBLE`** (destapada). Toda cara empieza en `ANON`, y solo hay dos formas de pasar a `VISIBLE`: el gesto o la lista blanca.

Todo esto va en **otro hilo**, sobre una copia del fotograma sin pixelar (para ver la mano y la cara hay que verlas sin tapar). Así, el vídeo no se frena.

### 5a. El gesto: la palma abierta

**Qué hace MediaPipe** (una librería de Google, con un modelo ya entrenado). Pasa por tres redes, una detrás de otra:
1. busca **palmas** en la imagen (una palma es rígida y casi cuadrada, así que es más fácil de encontrar que la mano entera);
2. en cada mano encontrada, saca sus **21 puntos**: la muñeca, los nudillos, las falanges y las puntas de los dedos;
3. con esos 21 puntos, **clasifica el gesto**: `Open_Palm` (palma abierta), `Closed_Fist` (puño), `Thumb_Up` (pulgar arriba)… con una puntuación.

Se ejecuta como mucho 1 de cada 3 fotogramas, en la GPU del móvil, y solo si hay alguna cara. Entre búsquedas, sigue a la mano desde donde la vio la última vez, en vez de buscarla de cero.

**Nuestras reglas para que el gesto cuente:**
- Es una `Open_Palm` con una puntuación ≥ 0,6.
- **Junto a la cara:** el centro de la palma (la media de la muñeca y los nudillos) cae al lado de la cara o por encima de ella. Como mucho, a 1,5 anchos de cara a cada lado, o a 1,5 altos por encima.
- **Pero no encima de la cara.** Taparse la cara con la mano es el gesto de "no me grabes", justo lo contrario.
- **Junto a una sola cara.** Si la palma está cerca de dos caras, no se sabe de quién es, y no cuenta para ninguna.
- **Mirando a cámara.** Se comprueba con los 5 puntos de YuNet: los ojos casi horizontales y la nariz centrada entre ellos. De perfil, no vale.
- **Durante 3 s seguidos.** Si MediaPipe pierde la mano un momento (≤ 1 s), la cuenta no se reinicia.

Si se cumple todo, esa cara pasa a `VISIBLE`.

### 5b. La lista blanca: guardar caras con SFace

**Qué es una firma.** **SFace** es una red que convierte una cara en **128 números** (un vector). Está entrenada para que dos fotos de la misma persona den vectores que apuntan casi en la misma dirección, y dos personas distintas, en direcciones distintas. A partir de la firma **no se puede reconstruir la cara**.

**Cómo se calcula la firma:**
1. **Alinear:** con los 5 puntos de YuNet (ojos, nariz y boca), la cara se gira y se escala para que esos puntos caigan siempre en el mismo sitio de una imagen de 112×112. Así, todas las caras llegan colocadas igual, aunque la cabeza esté algo inclinada.
2. Esa imagen pasa por la red, que da los 128 números.

**Dar de alta a alguien** (botón "Lista blanca" → "Dar de alta"):
1. La persona lee un texto de consentimiento y escribe su nombre.
2. La app recoge **5 firmas** de su cara, separadas al menos 300 ms. Cada una con estas condiciones:
	- tiene que haber **una sola cara** en plano, para no guardar a otra persona por error;
	- de frente;
	- y cerca (≥ 80 px de ancho).
3. Comprueba que las 5 firmas se parecen entre sí. Si no, pueden ser de dos personas, y se descartan.
4. Si todo va bien en menos de 20 s, se guarda.

**Qué se guarda:** solo el nombre, la fecha y las 5 firmas, en un fichero dentro de la app. **Nunca una foto.** No sale del móvil (está excluido de las copias de seguridad). Tocando a una persona en la lista se la borra.

**Reconocer a alguien:**
1. En los fotogramas en los que pasa YuNet, se calcula la firma de hasta 2 caras.
2. Se compara con las 5 firmas de cada persona guardada con la **similitud coseno**: 1 si los vectores apuntan igual, ~0 si no tienen nada que ver. Se toma la mejor de las 5.
3. Si es **≥ 0,45**, es esa persona. Ese umbral lo calibramos con LFW, un conjunto de fotos de famosos: con él, solo 1 de cada 50 000 parejas de personas distintas pasa por la misma persona.
4. Para no destapar por un acierto suelto, hace falta que **4 de los últimos 6 intentos** digan que es la misma persona. En cuanto uno falla, se vuelve a tapar.

### 5c. Recordar a quien ha hecho el gesto

Repetir el gesto cada vez que la cara se perdía un momento era molesto. Por eso, mientras alguien está destapado por el gesto, se guardan hasta 5 firmas suyas, **solo en memoria**. Si sale de plano y vuelve, se le reconoce como a la lista blanca, sin repetir el gesto.

No se escribe nada en disco. Se olvida al cerrar la app o con el botón "Olvidar gestos".

### 5d. Cuándo se vuelve a tapar

Una cara `VISIBLE` vuelve a `ANON` en cuanto hay una duda:
- YuNet no la ha visto en su última pasada, o el flujo la ha perdido;
- su caja **toca la de otra cara**. Al cruzarse, el tracker podría confundirlas y destapar a la otra persona;
- falla un reconocimiento de la lista blanca.

## 6. Pixelar

**Paso a paso**, para cada caja que hay que tapar:

1. **Margen:** la caja se amplía un 15 % por cada lado, para que no se escapen el pelo, las orejas o un borde si la caja va un poco desplazada. Luego se recorta a los bordes de la imagen.
2. **Tamaño de los bloques:** se quieren unos **8 bloques en el lado largo**, pero **ningún bloque de menos de 8 px**:
	- una cara cercana, de 200×240 px → bloques de 30 px → **7×8 bloques**;
	- una cara lejana, de 40×48 px → bloques de 8 px → 5×6 bloques.
	- Antes no había mínimo: en las caras lejanas salían bloques de 3–4 px, y apenas se distinguían de la cara sin tapar.
3. **Reducir:** esa zona se encoge a 7×8 píxeles con `resize` en modo `INTER_AREA`. Cada píxel nuevo es la **media de todos los píxeles de su bloque**: un filtro de caja, del tema 2.
4. **Ampliar:** se vuelve a estirar al tamaño original con `INTER_NEAREST`, que copia cada píxel pequeño a todo su bloque sin suavizar. Así salen **cuadrados de un solo color**.
5. Se escribe **directamente sobre el fotograma**, sin copias.

**Por qué no se puede deshacer:** una cara de 200×240 tiene 48 000 píxeles, y después de pixelarla solo quedan **56 colores**. El resto de la información desaparece, y muchas caras distintas darían los mismos 56 colores. Un desenfoque gaussiano, en cambio, conserva todos los píxeles, solo mezclados, y se puede deshacer en parte. Con bloques medianos, unas redes neuronales también lo consiguen, y por eso se usan tan pocos.

En `lab/anon/pixelate.py` está hecho a mano con NumPy (la media de cada bloque), y un test comprueba que da lo mismo que OpenCV.

## 7. Mostrar y grabar

- El fotograma ya pixelado se pinta en pantalla y, si se está grabando, **ese mismo** va al vídeo.
- Si algo falla en un fotograma, ese fotograma no se muestra. Nunca sale la imagen original.

---

## Lo clásico (la parte del temario)

Implementado a mano en Python/NumPy (`lab/`) y comprobado contra OpenCV. Algunos métodos se pueden activar en la app para compararlos:

| Método | Para qué | Resultado |
|---|---|---|
| Viola-Jones (cascadas Haar) | Alternativa a YuNet | Funciona, pero se le escapan más caras |
| NCC (buscar la cara por plantilla) | Alternativa al flujo óptico | La máscara acababa siguiendo a otra cosa: apagado |
| ORB + RANSAC (movimiento de la cámara) | Mejorar la predicción del tracker | Sin mejora clara: apagado |
| Sobel + Otsu + morfología, HOG+SVM | Matrículas | No llegaban: de ahí la CNN |

## Glosario

- **CNN:** red neuronal de convoluciones; aprende sola los filtros a partir de ejemplos.
- **IoU:** cuánto se solapan dos cajas (intersección / unión, de 0 a 1).
- **NMS:** de varias cajas sobre el mismo objeto, quedarse con la más segura.
- **Flujo óptico:** estimar cuánto se mueve cada punto entre dos fotogramas.
- **Firma (embedding):** un vector de números que resume una cara; se compara con la similitud coseno.
- **Fail-closed:** ante la duda, tapar.
