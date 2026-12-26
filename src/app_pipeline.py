"""Orchestrateur complet du projet Sujet 17 : enchaîne les 4 phases de bout en bout."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import cv2

from .config import (
    DATASET_YAML_PATH,
    FINETUNED_YOLO_PATH,
    IMG_SIZE,
    OUTPUTS_DIR,
    PREPROCESSED_DIR,
    PRETRAINED_YOLO_PATH,
    RAW_DATA_DIR,
    YOLO_DATASET_DIR,
)
from .dataset_utils import (
    convert_voc_dataset_to_yolo,
    convert_yolo_raw_to_3classes,
    extract_dataset_zip,
    generate_demo_dataset,
)
from .feature_extractor import YOLOv8FeatureExtractor
from .inference import run_inference_on_source
from .preprocessing import iter_images, preprocess_directory
from .train import train_ppe_model


def run_full_pipeline(
    demo: bool = True,
    demo_count: int = 24,
    epochs: int = 5,
    batch_size: int = 8,
    freeze_layers: int = 0,
    skip_train: bool = False,
    dataset_zip: Optional[Path] = None,
) -> None:
    """Exécute successivement les 4 phases du sujet 17 sur CPU."""
    print("=== PIPELINE COMPLET : DÉTECTION D'EPI (YOLOv8-nano) ===")

    raw_dataset_dir = RAW_DATA_DIR
    if dataset_zip is not None:
        dataset_format = extract_dataset_zip(dataset_zip, RAW_DATA_DIR)
        raw_dataset_dir = RAW_DATA_DIR / "_imported"
        print(f"[Dataset] Archive {dataset_format.upper()} extraite dans {raw_dataset_dir}")
    elif demo:
        print(f"\n[Préparation] Génération d'un mini dataset démo ({demo_count} images)...")
        generate_demo_dataset(raw_dir=RAW_DATA_DIR, num_images=demo_count)

    # Phase 1 : Prétraitement 416x416
    raw_images_dir = raw_dataset_dir / "images"
    if (not demo or dataset_zip is not None) and next(raw_dataset_dir.rglob("data.yaml"), None) is not None:
        stats = convert_yolo_raw_to_3classes(raw_dataset_dir, YOLO_DATASET_DIR, IMG_SIZE)
        raw_images_dir = YOLO_DATASET_DIR / "images" / "train"
        n_pre = stats["train"] + stats["val"] + stats.get("test", 0)
    else:
        n_pre = preprocess_directory(
            input_dir=raw_images_dir,
            output_dir=PREPROCESSED_DIR,
            target_size=IMG_SIZE,
            keep_aspect_ratio=True,
        )
        stats = convert_voc_dataset_to_yolo(
            raw_dir=raw_dataset_dir,
            output_dir=YOLO_DATASET_DIR,
            val_ratio=0.2,
            target_size=IMG_SIZE,
            preprocess_416=True,
        )
    print(f"[Phase 1 - Prétraitement] {n_pre} images en {IMG_SIZE}x{IMG_SIZE}")
    print(
        f"[Dataset YOLO] Train: {stats['train']} | Val: {stats['val']} | "
        f"Test: {stats.get('test', 0)} | Boîtes: {stats['annotations']}"
    )

    # Phase 2 : Extraction de caractéristiques convolutionnelles
    sample_image_path = next(iter_images(raw_images_dir), None)
    if sample_image_path is not None:
        img = cv2.imread(str(sample_image_path))
        if img is not None:
            extractor = YOLOv8FeatureExtractor(weights_path=PRETRAINED_YOLO_PATH, device="cpu")
            preprocessed, fmaps = extractor.extract_from_image(img, target_size=IMG_SIZE)
            saved = extractor.save_feature_visualizations(
                preprocessed,
                fmaps,
                output_dir=OUTPUTS_DIR / "feature_maps",
                prefix=sample_image_path.stem,
            )
            print("[Phase 2 - Feature Extraction] Cartes extraites depuis YOLOv8n pré-entraîné :")
            for name, fmap in fmaps.items():
                print(f"  - {name}: shape={fmap.shape}")
            for p in saved:
                print(f"  -> Image sauvegardée : {p}")

    # Phase 3 : Apprentissage / Fine-tuning
    weights_for_inference = FINETUNED_YOLO_PATH
    if not skip_train:
        print(f"\n[Phase 3 - Fine-tuning] Entraînement YOLOv8n ({epochs} époques, imgsz={IMG_SIZE}, CPU)...")
        summary = train_ppe_model(
            data_yaml=DATASET_YAML_PATH,
            base_weights=PRETRAINED_YOLO_PATH,
            output_weights=FINETUNED_YOLO_PATH,
            epochs=epochs,
            batch_size=batch_size,
            imgsz=IMG_SIZE,
            device="cpu",
            freeze_backbone_layers=freeze_layers,
        )
        print(f"[Phase 3 - Terminé] Poids enregistrés : {summary['best_weights']}")
    elif not FINETUNED_YOLO_PATH.exists():
        weights_for_inference = PRETRAINED_YOLO_PATH

    # Phase 4 : Reconnaissance / Inférence sur CPU sur les images de validation
    val_dir = YOLO_DATASET_DIR / "images" / "val"
    print(f"\n[Phase 4 - Inférence CPU] Évaluation sur {val_dir}...")
    summaries = run_inference_on_source(
        source=str(val_dir),
        weights_path=weights_for_inference,
        output_dir=OUTPUTS_DIR / "inference",
        conf=0.25,
        require_vest=None,
    )
    for item in summaries[:5]:
        rep = item["report"]
        print(
            f"  - {item['image']} | {item['inference_ms']} ms | "
            f"Conformes: {rep['compliant_count']}/{rep['total_persons']}"
        )
    print(f"\nRésultats complets enregistrés dans : {OUTPUTS_DIR / 'inference'}")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Orchestrateur complet Sujet 17 (PPE Detection).")
    parser.add_argument("--real", action="store_true", help="Utilise les données de data/raw sans générer de démo.")
    parser.add_argument("--demo-count", type=int, default=24, help="Nombre d'images démo.")
    parser.add_argument("--epochs", type=int, default=5, help="Nombre d'époques de fine-tuning.")
    parser.add_argument("--batch", type=int, default=8, help="Taille de batch.")
    parser.add_argument("--freeze", type=int, default=0, help="Couches backbone à geler.")
    parser.add_argument("--skip-train", action="store_true", help="Sauter le fine-tuning.")
    parser.add_argument("--dataset-zip", type=Path, default=None, help="Archive ZIP PPE fournie.")
    args = parser.parse_args(argv)

    run_full_pipeline(
        demo=not args.real,
        demo_count=args.demo_count,
        epochs=args.epochs,
        batch_size=args.batch,
        freeze_layers=args.freeze,
        skip_train=args.skip_train,
        dataset_zip=args.dataset_zip,
    )


if __name__ == "__main__":
    main()
