"""Componentes conexas (tema 4) a mano: las manchas blancas de una imagen binaria, con su caja y su área.

Etiquetado por tramos (runs), con 8-vecindad:
1. En cada fila, los tramos seguidos de píxeles blancos (con np.diff, sin recorrer píxel a píxel).
2. Un tramo se une (union-find) con los de la fila anterior que lo tocan, también en diagonal:
   [s, e) y [s', e') se tocan si s ≤ e' y s' ≤ e.
3. Cada clase de tramos unidos es una componente: su caja envolvente y su número de píxeles.

Equivale a las estadísticas de cv2.connectedComponentsWithStats(binaria, connectivity=8), y test_plates.py
lo comprueba. La caja de cada componente es la misma que el cv2.boundingRect de su contorno exterior, que es
lo que pide CLAUDE.md §5.3 ("contornos filtrados por relación de aspecto y por área").
"""

import numpy as np


def row_runs(row: np.ndarray):
    """Tramos [inicio, fin) de valores distintos de 0 en una fila."""
    padded = np.concatenate([[0], (row != 0).astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[0::2], edges[1::2]))


def connected_components(binary: np.ndarray) -> list:
    """Componentes (8-vecindad) de los píxeles distintos de 0: lista de (x, y, w, h, área), ordenada por
    (y, x) de su primer tramo."""
    runs = []            # (fila, inicio, fin)
    parent = []

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    prev = []            # índices de los tramos de la fila anterior
    for y in range(binary.shape[0]):
        current = []
        j = 0
        for s, e in row_runs(binary[y]):
            i = len(runs)
            runs.append((y, s, e))
            parent.append(i)
            current.append(i)
            # Los tramos de la fila anterior están ordenados: se avanza mientras ya no puedan tocar a este.
            while j < len(prev) and runs[prev[j]][2] < s:
                j += 1
            k = j
            while k < len(prev) and runs[prev[k]][1] <= e:
                ra, rb = root(i), root(prev[k])
                if ra != rb:
                    parent[ra] = rb
                k += 1
        prev = current

    boxes = {}
    for i, (y, s, e) in enumerate(runs):
        r = root(i)
        if r not in boxes:
            boxes[r] = [s, y, e, y + 1, 0, len(boxes)]      # x0, y0, x1, y1, área, orden
        b = boxes[r]
        b[0], b[1] = min(b[0], s), min(b[1], y)
        b[2], b[3] = max(b[2], e), max(b[3], y + 1)
        b[4] += e - s
    ordered = sorted(boxes.values(), key=lambda b: b[5])
    return [(int(x0), int(y0), int(x1 - x0), int(y1 - y0), int(area)) for x0, y0, x1, y1, area, _ in ordered]
