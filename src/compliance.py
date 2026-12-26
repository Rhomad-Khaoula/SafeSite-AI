"""Logique d'évaluation de conformité des Équipements de Protection Individuelle (EPI)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from .config import (
    HEAD_REGION_RATIO,
    MIN_OVERLAP_RATIO,
    TORSO_BOTTOM_RATIO,
    TORSO_TOP_RATIO,
)

BBox = Tuple[float, float, float, float]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class Detection:
    """Détection unitaire issue de YOLOv8."""

    class_name: str
    confidence: float
    bbox: BBox


@dataclass
class WorkerCompliance:
    """Statut de conformité EPI d'une personne détectée."""

    worker_id: int
    person_bbox: BBox
    confidence: float
    has_helmet: bool
    has_vest: bool
    status: str  # "CONFORME" ou "NON_CONFORME"
    missing_items: List[str] = field(default_factory=list)
    matched_helmet: OptionalBox = None
    matched_vest: OptionalBox = None


OptionalBox = Tuple[float, float, float, float] | None


@dataclass
class ComplianceReport:
    """Rapport agrégé de conformité EPI sur une image."""

    total_persons: int
    compliant_count: int
    non_compliant_count: int
    helmet_count: int
    vest_count: int
    compliance_rate: float
    workers: List[WorkerCompliance]
    standalone_ppe: List[Detection]

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_persons": self.total_persons,
            "compliant_count": self.compliant_count,
            "non_compliant_count": self.non_compliant_count,
            "helmet_count": self.helmet_count,
            "vest_count": self.vest_count,
            "compliance_rate": round(self.compliance_rate, 2),
            "workers": [
                {
                    "worker_id": w.worker_id,
                    "bbox": [round(v, 1) for v in w.person_bbox],
                    "confidence": round(w.confidence, 3),
                    "has_helmet": w.has_helmet,
                    "has_vest": w.has_vest,
                    "status": w.status,
                    "missing_items": w.missing_items,
                }
                for w in self.workers
            ],
        }


def _box_area(box: BBox) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersection_area(box_a: BBox, box_b: BBox) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _center_inside(inner: BBox, region: BBox) -> bool:
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def _matches_region(item_box: BBox, region_box: BBox, min_overlap: float = MIN_OVERLAP_RATIO) -> bool:
    """Vérifie si un équipement (casque/gilet) appartient à la zone cible d'une personne."""
    item_area = _box_area(item_box)
    if item_area <= 0:
        return False
    overlap_ratio = _intersection_area(item_box, region_box) / item_area
    return overlap_ratio >= min_overlap or _center_inside(item_box, region_box)


def _find_vest_below_head(
    head_box: BBox,
    vests: Sequence[Detection],
    used_indices: set[int],
) -> tuple[int | None, OptionalBox]:
    """Cherche un gilet directement sous une boîte 'helmet' ou 'head'."""
    hx1, hy1, hx2, hy2 = head_box
    hw = max(4.0, hx2 - hx1)
    hh = max(4.0, hy2 - hy1)
    torso_below: BBox = (hx1 - hw, hy2, hx2 + hw, hy2 + 3.0 * hh)
    for v_idx, vest in enumerate(vests):
        if v_idx not in used_indices and _matches_region(vest.bbox, torso_below):
            return v_idx, vest.bbox
    return None, None


def evaluate_compliance(
    detections: Sequence[Detection],
    require_vest: bool = True,
) -> ComplianceReport:
    """Associe casques, têtes nues et gilets à chaque personne et calcule la conformité EPI.

    Args:
        detections: Liste des détections (helmet, head, vest, person).
        require_vest: Si True (mode 3 classes helmet/vest/person), exige casque + gilet.
            Si False (mode casque seul / Hard Hat Workers), seul le casque est exigé.
    """
    persons = [d for d in detections if d.class_name == "person"]
    helmets = [d for d in detections if d.class_name == "helmet"]
    heads = [d for d in detections if d.class_name == "head"]
    vests = [d for d in detections if d.class_name == "vest"]

    workers: List[WorkerCompliance] = []
    matched_helmet_indices = set()
    matched_head_indices = set()
    matched_vest_indices = set()

    for idx, person in enumerate(persons, start=1):
        px1, py1, px2, py2 = person.bbox
        p_height = max(1.0, py2 - py1)
        p_width = max(1.0, px2 - px1)

        # Zone tête élargie légèrement vers le haut pour capter les casques posés sur la tête
        head_region: BBox = (
            px1 - 0.08 * p_width,
            py1 - 0.15 * p_height,
            px2 + 0.08 * p_width,
            py1 + HEAD_REGION_RATIO * p_height,
        )
        torso_region: BBox = (
            px1,
            py1 + TORSO_TOP_RATIO * p_height,
            px2,
            py1 + TORSO_BOTTOM_RATIO * p_height,
        )

        matched_helmet = None
        for h_idx, helmet in enumerate(helmets):
            if _matches_region(helmet.bbox, head_region):
                matched_helmet = helmet.bbox
                matched_helmet_indices.add(h_idx)
                break

        for hd_idx, head in enumerate(heads):
            if _matches_region(head.bbox, head_region):
                matched_head_indices.add(hd_idx)

        matched_vest = None
        for v_idx, vest in enumerate(vests):
            if _matches_region(vest.bbox, torso_region):
                matched_vest = vest.bbox
                matched_vest_indices.add(v_idx)
                break

        has_helmet = matched_helmet is not None
        has_vest = matched_vest is not None

        missing: List[str] = []
        if not has_helmet:
            missing.append("casque")
        if require_vest and not has_vest:
            missing.append("gilet")

        status = "CONFORME" if not missing else "NON_CONFORME"

        workers.append(
            WorkerCompliance(
                worker_id=idx,
                person_bbox=person.bbox,
                confidence=person.confidence,
                has_helmet=has_helmet,
                has_vest=has_vest,
                status=status,
                missing_items=missing,
                matched_helmet=matched_helmet,
                matched_vest=matched_vest,
            )
        )

    # Dans le dataset Kaggle Hard Hat Workers, la plupart des personnes sont annotées
    # directement par leur casque ('helmet') ou tête nue ('head') sans boîte 'person'.
    next_id = len(workers) + 1
    for h_idx, helmet in enumerate(helmets):
        if h_idx in matched_helmet_indices:
            continue
        matched_helmet_indices.add(h_idx)
        v_idx, matched_vest = _find_vest_below_head(helmet.bbox, vests, matched_vest_indices)
        if v_idx is not None:
            matched_vest_indices.add(v_idx)
        has_vest = matched_vest is not None
        missing = ["gilet"] if (require_vest and not has_vest) else []
        status = "CONFORME" if not missing else "NON_CONFORME"
        workers.append(
            WorkerCompliance(
                worker_id=next_id,
                person_bbox=helmet.bbox,
                confidence=helmet.confidence,
                has_helmet=True,
                has_vest=has_vest,
                status=status,
                missing_items=missing,
                matched_helmet=helmet.bbox,
                matched_vest=matched_vest,
            )
        )
        next_id += 1

    for hd_idx, head in enumerate(heads):
        if hd_idx in matched_head_indices:
            continue
        matched_head_indices.add(hd_idx)
        v_idx, matched_vest = _find_vest_below_head(head.bbox, vests, matched_vest_indices)
        if v_idx is not None:
            matched_vest_indices.add(v_idx)
        has_vest = matched_vest is not None
        missing = ["casque"] + (["gilet"] if (require_vest and not has_vest) else [])
        workers.append(
            WorkerCompliance(
                worker_id=next_id,
                person_bbox=head.bbox,
                confidence=head.confidence,
                has_helmet=False,
                has_vest=has_vest,
                status="NON_CONFORME",
                missing_items=missing,
                matched_vest=matched_vest,
            )
        )
        next_id += 1

    standalone_ppe = [
        h for i, h in enumerate(helmets) if i not in matched_helmet_indices
    ] + [
        v for i, v in enumerate(vests) if i not in matched_vest_indices
    ]

    compliant_count = sum(1 for w in workers if w.status == "CONFORME")
    total_persons = len(workers)
    non_compliant_count = total_persons - compliant_count
    rate = (compliant_count / total_persons * 100.0) if total_persons > 0 else 0.0

    return ComplianceReport(
        total_persons=total_persons,
        compliant_count=compliant_count,
        non_compliant_count=non_compliant_count,
        helmet_count=len(helmets),
        vest_count=len(vests),
        compliance_rate=rate,
        workers=workers,
        standalone_ppe=standalone_ppe,
    )
