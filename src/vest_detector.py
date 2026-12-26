"""Détecteur complémentaire de gilet haute visibilité (analyse HSV du torse).

Permet de vérifier la présence du gilet (jaune/vert fluo ou orange fluo) lorsque
le modèle YOLO utilisé a été entraîné uniquement sur casque/tête (ex: Hard Hat Workers Kaggle).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .compliance import BBox, Detection

# Plages HSV OpenCV (H: 0..179, S: 0..255, V: 0..255) pour les gilets EPI haute visibilité
HIVIS_YELLOW_GREEN_LOWER = np.array([18, 95, 110], dtype=np.uint8)
HIVIS_YELLOW_GREEN_UPPER = np.array([45, 255, 255], dtype=np.uint8)

HIVIS_ORANGE_LOWER = np.array([4, 125, 110], dtype=np.uint8)
HIVIS_ORANGE_UPPER = np.array([18, 255, 255], dtype=np.uint8)


def _estimate_torso_roi_from_head(head_box: BBox, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    """Estime la zone du torse directement sous une boîte 'helmet' ou 'head'."""
    hx1, hy1, hx2, hy2 = head_box
    hw = max(4.0, hx2 - hx1)
    hh = max(4.0, hy2 - hy1)

    tx1 = max(0, int(round(hx1 - 0.75 * hw)))
    tx2 = min(img_w, int(round(hx2 + 0.75 * hw)))
    ty1 = max(0, min(img_h, int(round(hy2 + 0.15 * hh))))
    ty2 = max(0, min(img_h, int(round(hy2 + 2.60 * hh))))
    return tx1, ty1, tx2, ty2


def _estimate_torso_roi_from_person(person_box: BBox, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    """Extrait la zone du torse à partir d'une boîte 'person'."""
    px1, py1, px2, py2 = person_box
    pw = max(4.0, px2 - px1)
    ph = max(4.0, py2 - py1)

    tx1 = max(0, int(round(px1 + 0.10 * pw)))
    tx2 = min(img_w, int(round(px2 - 0.10 * pw)))
    ty1 = max(0, min(img_h, int(round(py1 + 0.22 * ph))))
    ty2 = max(0, min(img_h, int(round(py1 + 0.68 * ph))))
    return tx1, ty1, tx2, ty2


def detect_hivis_vests_in_rois(
    image_bgr: np.ndarray,
    detections: Sequence[Detection],
    min_hivis_ratio: float = 0.16,
) -> List[Detection]:
    """Détecte les gilets haute visibilité dans les zones de torse des travailleurs détectés.

    Ignore les personnes ayant déjà une détection YOLO 'vest'.
    """
    if image_bgr is None or image_bgr.size == 0:
        return []

    img_h, img_w = image_bgr.shape[:2]
    existing_vests = [d for d in detections if d.class_name == "vest"]
    if existing_vests:
        return []

    rois: List[Tuple[int, int, int, int]] = []
    persons = [d for d in detections if d.class_name == "person"]
    if persons:
        for p in persons:
            rois.append(_estimate_torso_roi_from_person(p.bbox, img_w, img_h))
    else:
        for d in detections:
            if d.class_name in ("helmet", "head"):
                rois.append(_estimate_torso_roi_from_head(d.bbox, img_w, img_h))

    vest_detections: List[Detection] = []
    for tx1, ty1, tx2, ty2 in rois:
        if tx2 - tx1 < 8 or ty2 - ty1 < 8:
            continue

        roi_bgr = image_bgr[ty1:ty2, tx1:tx2]
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

        mask_yg = cv2.inRange(roi_hsv, HIVIS_YELLOW_GREEN_LOWER, HIVIS_YELLOW_GREEN_UPPER)
        mask_or = cv2.inRange(roi_hsv, HIVIS_ORANGE_LOWER, HIVIS_ORANGE_UPPER)
        mask = cv2.bitwise_or(mask_yg, mask_or)

        ratio = float(np.count_nonzero(mask)) / float(mask.size)
        if ratio < min_hivis_ratio:
            continue

        ys, xs = np.where(mask > 0)
        bx1 = float(tx1 + int(xs.min()))
        by1 = float(ty1 + int(ys.min()))
        bx2 = float(tx1 + int(xs.max()) + 1)
        by2 = float(ty1 + int(ys.max()) + 1)
        conf = min(0.95, 0.50 + ratio)
        vest_detections.append(Detection(class_name="vest", confidence=conf, bbox=(bx1, by1, bx2, by2)))

    return vest_detections
