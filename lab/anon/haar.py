"""Viola-Jones (tema 8) a mano con NumPy: imagen integral, características Haar y cascada con rechazo temprano.

Solo la detección: los clasificadores ya entrenados se leen del XML de OpenCV (aquí no se entrena nada).
Reproduce cv2.CascadeClassifier.detectMultiScale de OpenCV 4.x para cascadas de tocones (un nodo por
clasificador débil) sin características giradas, como haarcascade_frontalface_default y
haarcascade_profileface. test_haar.py comprueba que da exactamente las mismas detecciones.

Para dar lo mismo, y no solo algo parecido, hay que copiar estos detalles de OpenCV (cascadedetect.cpp):
- La pirámide reduce la IMAGEN (resize con INTER_LINEAR_EXACT), no la ventana: la ventana es siempre la
  del XML (24×24 en la frontal) y las características no se escalan.
- Las ventanas avanzan de 2 en 2 píxeles mientras la escala es < 2, y de 1 en 1 después.
- Si una ventana cae en la primera etapa, se salta la siguiente de la fila.
- Cada característica se normaliza por la desviación típica de la ventana, medida en el rectángulo
  interior (sin el borde de 1 píxel). Las ventanas casi lisas (σ ≤ 10) se descartan sin evaluarlas.
- Al leer el XML, a cada umbral de etapa se le resta 1e-5.
- Las características se calculan en float32 y la suma de cada etapa en float64.

cv2 solo se usa para la pirámide (cv2.resize): reducir una imagen no es lo que se aprende aquí.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import cv2
import numpy as np

THRESHOLD_EPS = np.float32(1e-5)   # OpenCV lo resta a cada umbral de etapa al leer el XML
MAX_INV_STD = 0.1                  # se descarta la ventana si 1/σ ≥ 0,1, es decir, si σ ≤ 10
GROUP_EPS = 0.2                    # tolerancia para agrupar detecciones (la de detectMultiScale)
MAX_RECTS = 3                      # rectángulos por característica Haar


def cv_round(v) -> int:
    """Como cvRound de OpenCV: al entero más cercano, y los empates al par (igual que np.rint)."""
    return int(np.rint(v))


# --- Imagen integral ---

def integral_images(gray: np.ndarray):
    """Imagen integral y de cuadrados (int64), con una fila y una columna de ceros delante, como cv2.integral2:
    ii[y, x] = suma de gray[:y, :x]. Con ellas, la suma de cualquier rectángulo cuesta 4 accesos."""
    g = gray.astype(np.int64)
    h, w = g.shape
    ii = np.zeros((h + 1, w + 1), np.int64)
    sq = np.zeros((h + 1, w + 1), np.int64)
    ii[1:, 1:] = g.cumsum(axis=0).cumsum(axis=1)
    sq[1:, 1:] = (g * g).cumsum(axis=0).cumsum(axis=1)
    return ii, sq


def rect_sum(ii: np.ndarray, x, y, w: int, h: int):
    """Suma de los píxeles del rectángulo (x, y, w, h) a partir de la imagen integral. x e y pueden ser arrays."""
    return ii[y + h, x + w] - ii[y, x + w] - ii[y + h, x] + ii[y, x]


# --- Cascada (XML de OpenCV) ---

@dataclass
class Cascade:
    win_w: int
    win_h: int
    stage_thresholds: np.ndarray   # float32, ya con THRESHOLD_EPS restado
    stage_sizes: list              # número de tocones de cada etapa
    feature_idx: np.ndarray        # por tocón: qué característica mira
    thresholds: np.ndarray         # por tocón, float32
    left: np.ndarray               # por tocón, float32: lo que suma si característica < umbral
    right: np.ndarray              # por tocón, float32: lo que suma si no
    rects: np.ndarray              # por característica: MAX_RECTS × (x, y, w, h), int
    weights: np.ndarray            # por característica: MAX_RECTS pesos, float32 (0 si no hay rectángulo)

    def stage_range(self, stage: int) -> slice:
        """Tocones de la etapa `stage` (van seguidos)."""
        start = sum(self.stage_sizes[:stage])
        return slice(start, start + self.stage_sizes[stage])


def load_cascade(path) -> Cascade:
    """Lee una cascada Haar del formato XML nuevo de OpenCV. Solo tocones y sin características giradas."""
    c = ET.parse(path).getroot().find("cascade")
    if c.findtext("stageType").strip() != "BOOST" or c.findtext("featureType").strip() != "HAAR":
        raise ValueError(f"{path}: solo cascadas BOOST + HAAR")

    stage_thresholds, stage_sizes = [], []
    feature_idx, thresholds, left, right = [], [], [], []
    for stage in c.find("stages"):
        stage_thresholds.append(np.float32(float(stage.findtext("stageThreshold"))) - THRESHOLD_EPS)
        weak = stage.find("weakClassifiers")
        stage_sizes.append(len(weak))
        for wc in weak:
            nodes = wc.findtext("internalNodes").split()
            if len(nodes) != 4:
                raise ValueError(f"{path}: solo cascadas de tocones (un nodo por clasificador débil)")
            leaves = wc.findtext("leafValues").split()
            feature_idx.append(int(nodes[2]))
            thresholds.append(float(nodes[3]))
            left.append(float(leaves[0]))
            right.append(float(leaves[1]))

    features = list(c.find("features"))
    rects = np.zeros((len(features), MAX_RECTS, 4), np.int64)
    weights = np.zeros((len(features), MAX_RECTS), np.float32)
    for i, f in enumerate(features):
        if f.findtext("tilted", "0").strip() not in ("", "0"):
            raise ValueError(f"{path}: las características giradas no están soportadas")
        for j, r in enumerate(f.find("rects")):
            x, y, w, h, weight = r.text.split()
            rects[i, j] = (int(x), int(y), int(w), int(h))
            weights[i, j] = np.float32(float(weight))

    return Cascade(
        win_w=int(c.findtext("width")),
        win_h=int(c.findtext("height")),
        stage_thresholds=np.array(stage_thresholds, np.float32),
        stage_sizes=stage_sizes,
        feature_idx=np.array(feature_idx),
        thresholds=np.array(thresholds, np.float32),
        left=np.array(left, np.float32),
        right=np.array(right, np.float32),
        rects=rects,
        weights=weights,
    )


# --- Evaluación de la cascada ---

def feature_values(cascade: Cascade, features: np.ndarray, ii: np.ndarray, x, y) -> np.ndarray:
    """Valor (sin normalizar) de cada característica de `features` en cada ventana con origen (x, y): la suma
    ponderada de sus rectángulos. Devuelve una matriz ventanas × características, en float32 y en el mismo
    orden que OpenCV: (w0·s0 + w1·s1) + w2·s2. Un rectángulo que no existe tiene peso 0 y suma 0."""
    r = cascade.rects[features]                       # características × MAX_RECTS × (x, y, w, h)
    xs = x[:, None, None] + r[None, :, :, 0]          # ventanas × características × MAX_RECTS
    ys = y[:, None, None] + r[None, :, :, 1]
    sums = rect_sum(ii, xs, ys, r[None, :, :, 2], r[None, :, :, 3]).astype(np.float32)
    terms = cascade.weights[features][None] * sums
    return (terms[..., 0] + terms[..., 1]) + terms[..., 2]


def stage_sums(cascade: Cascade, stage: int, ii: np.ndarray, x, y, inv_std) -> np.ndarray:
    """Suma de la etapa `stage` en cada ventana: cada tocón aporta `left` o `right` según su característica
    (normalizada por la σ de la ventana) quede por debajo de su umbral o no.

    Todos los tocones de la etapa a la vez. La suma se acumula en float64 y en orden (cumsum), como el
    bucle de OpenCV: np.sum suma por parejas y podría diferir en el último bit."""
    k = cascade.stage_range(stage)
    values = feature_values(cascade, cascade.feature_idx[k], ii, x, y) * inv_std[:, None]
    leaves = np.where(values < cascade.thresholds[k], cascade.left[k], cascade.right[k]).astype(np.float64)
    return np.cumsum(leaves, axis=1)[:, -1] if len(x) else np.zeros(0)


def variance_normalization(cascade: Cascade, ii: np.ndarray, sq: np.ndarray, x, y):
    """Para cada ventana: si se evalúa (no es casi lisa) y 1/(área·σ) en float32, que multiplica a cada
    característica. Se mide en el rectángulo interior de la ventana, sin el borde de 1 píxel."""
    w, h = cascade.win_w - 2, cascade.win_h - 2
    area = float(w * h)
    s = rect_sum(ii, x + 1, y + 1, w, h).astype(np.float64)
    s2 = rect_sum(sq, x + 1, y + 1, w, h).astype(np.float64)
    nf = area * s2 - s * s                       # = (área · σ)²
    ok = nf > 0
    inv = np.ones(len(x), np.float32)
    inv[ok] = (1.0 / np.sqrt(nf[ok])).astype(np.float32)
    ok &= area * inv.astype(np.float64) < MAX_INV_STD
    return ok, inv


def pyramid_scales(img_w: int, img_h: int, cascade: Cascade, scale_factor: float,
                   min_size=(0, 0), max_size=(0, 0)) -> list:
    """Escalas de la pirámide, como CascadeClassifier: de 1 en adelante, multiplicando por scale_factor,
    mientras la imagen reducida sea mayor que la ventana. min_size y max_size, en píxeles de la original."""
    if max_size[0] == 0 or max_size[1] == 0:
        max_size = (img_w, img_h)
    scales = []
    factor = 1.0
    while True:
        win_w, win_h = cv_round(cascade.win_w * factor), cv_round(cascade.win_h * factor)
        if cv_round(img_w / factor) - cascade.win_w <= 0 or cv_round(img_h / factor) - cascade.win_h <= 0:
            break
        if win_w > max_size[0] or win_h > max_size[1]:
            break
        if win_w >= min_size[0] and win_h >= min_size[1]:
            scales.append(np.float32(factor))   # OpenCV guarda las escalas en float
        factor *= scale_factor
    return scales


def detect_raw(gray: np.ndarray, cascade: Cascade, scale_factor: float, min_size=(0, 0), max_size=(0, 0)):
    """Todas las ventanas que pasan todas las etapas, sin agrupar.

    Devuelve (rects, sums): cada rect es (x, y, w, h) en la imagen original, SIN recortar al borde (OpenCV
    agrupa sin recortar y recorta al final), y sums es la suma de la última etapa de cada uno (como los
    levelWeights de detectMultiScale3). clip_rects(rects) da lo mismo que detectMultiScale con minNeighbors=0.
    """
    img_h, img_w = gray.shape
    rects, sums = [], []
    for scale in pyramid_scales(img_w, img_h, cascade, scale_factor, min_size, max_size):
        sw = cv_round(np.float32(img_w) / scale)
        sh = cv_round(np.float32(img_h) / scale)
        layer = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_LINEAR_EXACT)
        ii, sq = integral_images(layer)

        # Todas las posiciones de la ventana en esta escala, de 2 en 2 (o de 1 en 1 si la escala es ≥ 2).
        step = 1 if scale >= 2 else 2
        ys, xs = np.mgrid[0:sh + 1 - cascade.win_h:step, 0:sw + 1 - cascade.win_w:step]
        x, y = xs.ravel(), ys.ravel()

        # Etapa 0 en todas las ventanas, para poder aplicar el salto: si una ventana válida cae en la
        # primera etapa, OpenCV no evalúa la siguiente de la fila.
        valid, inv_std = variance_normalization(cascade, ii, sq, x, y)
        first = stage_sums(cascade, 0, ii, x, y, inv_std)
        fail0 = (valid & (first < cascade.stage_thresholds[0])).reshape(xs.shape)
        evaluated = np.ones(xs.shape, bool)
        for col in range(1, xs.shape[1]):
            evaluated[:, col] = ~(evaluated[:, col - 1] & fail0[:, col - 1])

        # Rechazo temprano: solo siguen las ventanas que han pasado la etapa anterior.
        alive = np.flatnonzero(evaluated.ravel() & valid & ~fail0.ravel())
        x, y, inv_std, last = x[alive], y[alive], inv_std[alive], first[alive]
        for stage in range(1, len(cascade.stage_sizes)):
            if len(x) == 0:
                break
            last = stage_sums(cascade, stage, ii, x, y, inv_std)
            keep = last >= cascade.stage_thresholds[stage]
            x, y, inv_std, last = x[keep], y[keep], inv_std[keep], last[keep]

        win_w, win_h = cv_round(np.float32(cascade.win_w) * scale), cv_round(np.float32(cascade.win_h) * scale)
        for xi, yi, si in zip(x, y, last):
            rects.append((cv_round(np.float32(xi) * scale), cv_round(np.float32(yi) * scale), win_w, win_h))
            sums.append(float(si))
    return rects, sums


def clip_rects(rects, img_w: int, img_h: int) -> list:
    """Recorta cada rectángulo al borde de la imagen y quita los que quedan vacíos (clipObjects de OpenCV).
    Hace falta porque, al volver a la imagen original, una ventana puede salirse un poco por el redondeo."""
    out = []
    for x, y, w, h in rects:
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, img_w), min(y + h, img_h)
        if x1 > x0 and y1 > y0:
            out.append((x0, y0, x1 - x0, y1 - y0))
    return out


# --- Agrupar detecciones (minNeighbors) ---

def _similar(a, b, eps: float) -> bool:
    """Dos rectángulos son "el mismo" si sus 4 lados distan como mucho eps × el tamaño medio (SimilarRects)."""
    delta = eps * (min(a[2], b[2]) + min(a[3], b[3])) * 0.5
    return (abs(a[0] - b[0]) <= delta and abs(a[1] - b[1]) <= delta
            and abs(a[0] + a[2] - b[0] - b[2]) <= delta and abs(a[1] + a[3] - b[1] - b[3]) <= delta)


def _partition(rects, eps: float) -> list:
    """Clases de equivalencia (cierre transitivo de _similar) con union-find. Las clases se numeran por
    orden de aparición, como cv::partition. Cada rectángulo se compara con todos los siguientes a la vez
    (la misma condición que _similar, vectorizada)."""
    r = np.asarray(rects, np.float64).reshape(-1, 4)
    x0, y0, w, h = r.T
    x1, y1 = x0 + w, y0 + h
    parent = list(range(len(rects)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(rects) - 1):
        j = slice(i + 1, None)
        delta = eps * (np.minimum(w[i], w[j]) + np.minimum(h[i], h[j])) * 0.5
        similar = ((np.abs(x0[i] - x0[j]) <= delta) & (np.abs(y0[i] - y0[j]) <= delta)
                   & (np.abs(x1[i] - x1[j]) <= delta) & (np.abs(y1[i] - y1[j]) <= delta))
        for k in np.flatnonzero(similar) + i + 1:
            parent[root(i)] = root(int(k))
    labels, numbers = [], {}
    for i in range(len(rects)):
        labels.append(numbers.setdefault(root(i), len(numbers)))
    return labels


def group_rectangles(rects, group_threshold: int, eps: float = GROUP_EPS):
    """Agrupa detecciones solapadas, como cv2.groupRectangles: cada grupo da su rectángulo medio, y se
    queda si tiene más de group_threshold miembros (el minNeighbors de detectMultiScale) y no está dentro
    de otro grupo más votado. Devuelve (rects, votos)."""
    rects = [tuple(int(v) for v in r) for r in rects]
    if group_threshold <= 0 or not rects:
        return rects, [1] * len(rects)

    labels = _partition(rects, eps)
    n = max(labels) + 1
    acc = np.zeros((n, 4), np.int64)
    votes = np.zeros(n, np.int64)
    for r, label in zip(rects, labels):
        acc[label] += r
        votes[label] += 1
    means = []
    for k in range(n):
        s = np.float32(1) / np.float32(votes[k])   # en float32, como OpenCV
        means.append(tuple(cv_round(np.float32(v) * s) for v in acc[k]))

    out, out_votes = [], []
    for i in range(n):
        if votes[i] <= group_threshold:
            continue
        x1, y1, w1, h1 = means[i]
        inside = False
        for j in range(n):
            if j == i or votes[j] <= group_threshold:
                continue
            x2, y2, w2, h2 = means[j]
            dx, dy = cv_round(w2 * eps), cv_round(h2 * eps)
            # Un grupo pequeño dentro de uno más votado (una "cara" dentro de otra) se descarta.
            if (x1 >= x2 - dx and y1 >= y2 - dy and x1 + w1 <= x2 + w2 + dx and y1 + h1 <= y2 + h2 + dy
                    and (votes[j] > max(3, votes[i]) or votes[i] < 3)):
                inside = True
                break
        if not inside:
            out.append(means[i])
            out_votes.append(int(votes[i]))
    return out, out_votes


def detect(gray: np.ndarray, cascade: Cascade, scale_factor: float, min_neighbors: int,
           min_size=(0, 0), max_size=(0, 0)) -> list:
    """Como cv2.CascadeClassifier.detectMultiScale: detecciones agrupadas, (x, y, w, h) en la imagen original.
    Se agrupa con las ventanas sin recortar y se recorta el resultado, en ese orden, como OpenCV."""
    rects, _ = detect_raw(gray, cascade, scale_factor, min_size, max_size)
    grouped, _ = group_rectangles(rects, min_neighbors)
    return clip_rects(grouped, gray.shape[1], gray.shape[0])
