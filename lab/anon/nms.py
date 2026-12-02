"""Supresión de no máximos (NMS): de cada grupo de cajas solapadas, se queda la de más puntuación.

Gemelo de android/.../detect/Nms.kt (mismos casos de test). Equivale a cv2.dnn.NMSBoxes, y test_nms.py
lo comprueba. En la app junta las detecciones del modo clásico (frontal, perfil y perfil espejado).
"""

from anon.boxes import iou


def nms(boxes, scores, iou_threshold: float) -> list:
    """Índices de las cajas que se quedan, de mayor a menor puntuación.

    Se recorren de mayor a menor puntuación, y una caja se descarta si su IoU con alguna de las ya
    elegidas pasa de iou_threshold. Con puntuaciones iguales, gana la que va antes en la lista.
    """
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])   # sorted es estable: los empates, en orden
    keep = []
    for i in order:
        if all(iou(boxes[i], boxes[k]) <= iou_threshold for k in keep):
            keep.append(i)
    return keep
