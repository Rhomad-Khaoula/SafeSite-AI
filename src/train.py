"""Phase 3 : Fine-tuning (ou évaluation directe) de YOLOv8-nano sur les classes PPE."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from ultralytics import YOLO, settings

from .config import (
    DATASET_YAML_PATH,
    FINETUNED_YOLO_PATH,
    IMG_SIZE,
    OUTPUTS_DIR,
    PRETRAINED_YOLO_PATH,
)


def train_ppe_model(
    data_yaml: Path = DATASET_YAML_PATH,
    base_weights: Path = PRETRAINED_YOLO_PATH,
    output_weights: Path = FINETUNED_YOLO_PATH,
    epochs: int = 10,
    batch_size: int = 8,
    imgsz: int = IMG_SIZE,
    device: str = "cpu",
    freeze_backbone_layers: int = 0,
    project_dir: Path = OUTPUTS_DIR / "training",
    run_name: str = "yolov8n_ppe",
) -> Dict[str, Any]:
    """Effectue le fine-tuning de YOLOv8-nano sur le dataset PPE (3 classes : helmet, vest, person).

    Args:
        freeze_backbone_layers: Nombre de premières couches à geler (ex: 10 pour geler tout
            le backbone CSPDarknet et n'entraîner que le neck/head ; 0 pour fine-tuning complet).
    """
    data_yaml = Path(data_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Fichier dataset YAML introuvable : {data_yaml}")

    # Évite les conflits avec une installation locale récente de MLflow (./mlruns déprécié)
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    settings.update({"mlflow": False})

    model = YOLO(str(base_weights))
    train_kwargs: Dict[str, Any] = {
        "data": str(data_yaml.resolve()),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch_size,
        "device": device,
        "project": str(project_dir.resolve()),
        "name": run_name,
        "exist_ok": True,
        "pretrained": True,
        "workers": 0,  # Évite les surcoûts multiprocessing sous Windows CPU
        "verbose": True,
    }
    if freeze_backbone_layers > 0:
        train_kwargs["freeze"] = freeze_backbone_layers

    results = model.train(**train_kwargs)

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    source_pt = best_pt if best_pt.exists() else last_pt

    output_weights = Path(output_weights)
    output_weights.parent.mkdir(parents=True, exist_ok=True)
    if source_pt.exists():
        shutil.copy2(source_pt, output_weights)

    metrics = {}
    if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
        metrics = {k: float(v) for k, v in results.results_dict.items()}

    return {
        "best_weights": str(output_weights),
        "save_dir": str(save_dir),
        "metrics": metrics,
    }


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Phase 3 : Fine-tuning YOLOv8-nano pour la détection d'EPI (helmet, vest, person)."
    )
    parser.add_argument("--data", type=Path, default=DATASET_YAML_PATH, help="Fichier dataset YAML.")
    parser.add_argument("--weights", type=Path, default=PRETRAINED_YOLO_PATH, help="Poids de départ.")
    parser.add_argument("--output-weights", type=Path, default=FINETUNED_YOLO_PATH, help="Poids finaux.")
    parser.add_argument("--epochs", type=int, default=10, help="Nombre d'époques.")
    parser.add_argument("--batch", type=int, default=8, help="Taille de batch.")
    parser.add_argument("--imgsz", type=int, default=IMG_SIZE, help="Résolution (défaut: 416).")
    parser.add_argument("--device", type=str, default="cpu", help="cpu ou 0 pour GPU.")
    parser.add_argument(
        "--freeze",
        type=int,
        default=0,
        help="Nombre de couches du backbone à geler (0 = tout entraîner, 10 = backbone figé).",
    )
    args = parser.parse_args(argv)

    summary = train_ppe_model(
        data_yaml=args.data,
        base_weights=args.weights,
        output_weights=args.output_weights,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        freeze_backbone_layers=args.freeze,
    )
    print(f"[Phase 3] Entraînement terminé. Modèle sauvegardé : {summary['best_weights']}")
    if summary["metrics"]:
        for k, v in summary["metrics"].items():
            print(f"  - {k}: {v:.4f}")


if __name__ == "__main__":
    main()
