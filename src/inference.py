"""Phase 4 : Inférence sur CPU, affichage des boîtes englobantes et conformité EPI."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from ultralytics import YOLO

from .compliance import ComplianceReport, Detection, evaluate_compliance
from .config import (
    CLASS_COLORS_BGR,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    FINETUNED_YOLO_PATH,
    IMG_SIZE,
    OUTPUTS_DIR,
    PRETRAINED_YOLO_PATH,
    STATUS_COLORS_BGR,
)
from .preprocessing import iter_images, letterbox_resize
from .vest_detector import detect_hivis_vests_in_rois

# Permet d'associer les noms COCO ou français éventuels aux classes canoniques
CANONICAL_NAME_MAP = {
    "helmet": "helmet",
    "hardhat": "helmet",
    "casque": "helmet",
    "head": "head",
    "no_helmet": "head",
    "vest": "vest",
    "safety_vest": "vest",
    "safety vest": "vest",
    "gilet": "vest",
    "person": "person",
    "personne": "person",
    "worker": "person",
}


class PPEInferenceEngine:
    """Moteur d'inférence CPU pour la détection d'EPI et la vérification de conformité."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        imgsz: int = IMG_SIZE,
        require_vest: Optional[bool] = None,
        detect_vest_hsv: bool = False,
        device: str = "cpu",
    ) -> None:
        if weights_path is None:
            weights_path = FINETUNED_YOLO_PATH if FINETUNED_YOLO_PATH.exists() else PRETRAINED_YOLO_PATH

        self.weights_path = Path(weights_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.detect_vest_hsv = detect_vest_hsv
        self.device = device
        self.model = YOLO(str(self.weights_path))
        if require_vest is None:
            model_names = {str(v).lower().replace(" ", "_") for v in self.model.names.values()}
            has_vest_class = (
                "vest" in model_names or "safety_vest" in model_names or "gilet" in model_names
            )
            self.require_vest = has_vest_class or detect_vest_hsv
        else:
            self.require_vest = require_vest

    def predict_image(
        self,
        image_bgr: np.ndarray,
        preprocess_letterbox: bool = True,
    ) -> Dict[str, object]:
        """Exécute le prétraitement 416x416, l'inférence CPU et l'évaluation de conformité."""
        work_img = image_bgr
        if preprocess_letterbox:
            work_img, _ = letterbox_resize(image_bgr, target_size=self.imgsz)

        t0 = time.perf_counter()
        results = self.model.predict(
            source=work_img,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        detections: List[Detection] = []
        result = results[0]
        names = result.names

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls.item())
                raw_name = str(names.get(cls_id, cls_id)).lower()
                canonical = CANONICAL_NAME_MAP.get(raw_name)
                if canonical is None:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf.item())
                detections.append(Detection(class_name=canonical, confidence=conf, bbox=(x1, y1, x2, y2)))

        if self.detect_vest_hsv:
            detections.extend(detect_hivis_vests_in_rois(work_img, detections))

        report = evaluate_compliance(detections, require_vest=self.require_vest)
        annotated = draw_annotated_image(work_img, detections, report, inference_ms)

        return {
            "annotated_image": annotated,
            "detections": detections,
            "report": report,
            "inference_ms": inference_ms,
        }


def draw_annotated_image(
    image_bgr: np.ndarray,
    detections: List[Detection],
    report: ComplianceReport,
    inference_ms: float,
) -> np.ndarray:
    """Dessine les boîtes englobantes (casque, gilet, personne) et le statut de conformité."""
    canvas = image_bgr.copy()

    # 1. Boîtes EPI (casque, gilet)
    for det in detections:
        if det.class_name == "person":
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        color = CLASS_COLORS_BGR.get(det.class_name, (200, 200, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        _draw_label(canvas, label, (x1, max(16, y1 - 4)), color)

    # 2. Boîtes Personne colorées selon la conformité
    for worker in report.workers:
        x1, y1, x2, y2 = [int(round(v)) for v in worker.person_bbox]
        status_color = STATUS_COLORS_BGR[worker.status]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), status_color, 2)

        if worker.status == "CONFORME":
            tag = f"#{worker.worker_id} CONFORME"
        else:
            missing_txt = "+".join(worker.missing_items)
            tag = f"#{worker.worker_id} NON CONFORME ({missing_txt})"
        _draw_label(canvas, tag, (x1, max(18, y1 - 6)), status_color)

    # 3. Bandeau de synthèse en haut de l'image
    fps = 1000.0 / max(inference_ms, 1e-3)
    summary = (
        f"CPU: {inference_ms:.1f}ms ({fps:.1f} FPS) | "
        f"Pers: {report.total_persons} | "
        f"Conformes: {report.compliant_count} | "
        f"Non-conf: {report.non_compliant_count}"
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 26), (25, 25, 25), -1)
    cv2.putText(
        canvas,
        summary,
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _draw_label(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    bg_color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    cv2.rectangle(canvas, (x, y - th - 4), (x + tw + 6, y + baseline), bg_color, -1)
    cv2.putText(canvas, text, (x + 3, y - 2), font, scale, (15, 15, 15), thickness, cv2.LINE_AA)


def run_inference_on_source(
    source: str,
    weights_path: Optional[Path] = None,
    output_dir: Path = OUTPUTS_DIR / "inference",
    conf: float = DEFAULT_CONF_THRESHOLD,
    require_vest: Optional[bool] = None,
    detect_vest_hsv: bool = False,
) -> List[Dict[str, object]]:
    """Lance l'inférence CPU sur une image, un dossier ou la webcam ('0')."""
    engine = PPEInferenceEngine(
        weights_path=weights_path,
        conf_threshold=conf,
        require_vest=require_vest,
        detect_vest_hsv=detect_vest_hsv,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if source == "0":
        _run_webcam(engine)
        return []

    src_path = Path(source)
    if not src_path.exists():
        raise FileNotFoundError(f"Source introuvable : {source}")

    image_paths = list(iter_images(src_path)) if src_path.is_dir() else [src_path]
    summaries: List[Dict[str, object]] = []

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        res = engine.predict_image(img, preprocess_letterbox=True)
        out_img_path = output_dir / f"{img_path.stem}_pred.jpg"
        cv2.imwrite(str(out_img_path), res["annotated_image"])

        report: ComplianceReport = res["report"]  # type: ignore[assignment]
        item_summary = {
            "image": img_path.name,
            "output_image": str(out_img_path),
            "inference_ms": round(float(res["inference_ms"]), 2),
            "report": report.to_dict(),
        }
        summaries.append(item_summary)

    report_json = output_dir / "compliance_report.json"
    report_json.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    return summaries


def _run_webcam(engine: PPEInferenceEngine) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Impossible d'ouvrir la webcam (index 0).")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = engine.predict_image(frame, preprocess_letterbox=True)
            cv2.imshow("Detection EPI (CPU) - Quitter: Q", res["annotated_image"])
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 4 : Inférence CPU et conformité EPI.")
    parser.add_argument("--source", type=str, required=True, help="Image, dossier ou '0' (webcam).")
    parser.add_argument("--weights", type=Path, default=None, help="Chemin du modèle .pt.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "inference", help="Sortie.")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF_THRESHOLD, help="Seuil de confiance.")
    parser.add_argument(
        "--helmet-only",
        action="store_true",
        help="Mode 2 classes (exige uniquement le casque, sans gilet).",
    )
    parser.add_argument(
        "--require-vest",
        action="store_true",
        help="Exige la présence du gilet pour être CONFORME.",
    )
    parser.add_argument(
        "--detect-vest-hsv",
        action="store_true",
        help="Active la détection de gilet haute visibilité (HSV) sur le torse et exige le gilet.",
    )
    args = parser.parse_args(argv)

    req_vest: Optional[bool] = None
    if args.helmet_only:
        req_vest = False
    elif args.require_vest or args.detect_vest_hsv:
        req_vest = True

    summaries = run_inference_on_source(
        source=args.source,
        weights_path=args.weights,
        output_dir=args.output_dir,
        conf=args.conf,
        require_vest=req_vest,
        detect_vest_hsv=args.detect_vest_hsv,
    )
    for s in summaries:
        rep = s["report"]
        print(
            f"[Phase 4] {s['image']} | {s['inference_ms']} ms | "
            f"Conformes: {rep['compliant_count']}/{rep['total_persons']} "
            f"({rep['compliance_rate']}%) -> {s['output_image']}"
        )


if __name__ == "__main__":
    main()
