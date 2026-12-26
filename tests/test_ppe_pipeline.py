"""Tests unitaires et d'intégration pour le pipeline de détection d'EPI (Sujet 17)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from src.compliance import Detection, evaluate_compliance
from src.config import IMG_SIZE, PRETRAINED_YOLO_PATH
from src.dataset_utils import (
    convert_voc_dataset_to_yolo,
    convert_yolo_raw_to_3classes,
    extract_dataset_zip,
    generate_demo_dataset,
    parse_voc_xml,
)
from src.feature_extractor import YOLOv8FeatureExtractor
from src.inference import PPEInferenceEngine
from src.preprocessing import image_to_tensor_array, letterbox_resize, transform_bbox_letterbox
from src.vest_detector import detect_hivis_vests_in_rois


class TestPreprocessing(unittest.TestCase):
    def test_letterbox_resize_preserves_target_shape_and_maps_bbox(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        resized, meta = letterbox_resize(img, target_size=IMG_SIZE)
        self.assertEqual(resized.shape, (416, 416, 3))
        self.assertEqual(meta.pad_left, 0)
        self.assertGreater(meta.pad_top, 0)

        nx1, ny1, nx2, ny2 = transform_bbox_letterbox((100.0, 100.0, 300.0, 300.0), meta)
        self.assertGreater(nx2, nx1)
        self.assertGreater(ny2, ny1)

    def test_image_to_tensor_array_shape_and_range(self) -> None:
        img = np.full((416, 416, 3), 255, dtype=np.uint8)
        arr = image_to_tensor_array(img)
        self.assertEqual(arr.shape, (1, 3, 416, 416))
        self.assertAlmostEqual(float(arr.max()), 1.0, places=5)
        self.assertAlmostEqual(float(arr.min()), 1.0, places=5)


class TestDatasetPreparation(unittest.TestCase):
    def test_demo_generation_and_voc_to_yolo_conversion(self) -> None:
        tmp_dir = Path(tempfile.mkdtemp())
        try:
            raw_dir = tmp_dir / "raw"
            yolo_dir = tmp_dir / "yolo"
            generate_demo_dataset(raw_dir=raw_dir, num_images=6, seed=7)

            xml_files = list((raw_dir / "annotations").glob("*.xml"))
            self.assertEqual(len(xml_files), 6)
            _, w, h, objs = parse_voc_xml(xml_files[0])
            self.assertEqual((w, h), (640, 480))
            self.assertGreater(len(objs), 0)

            stats = convert_voc_dataset_to_yolo(
                raw_dir=raw_dir,
                output_dir=yolo_dir,
                val_ratio=0.33,
                target_size=416,
                preprocess_416=True,
                yaml_path=tmp_dir / "dataset.yaml",
            )
            self.assertEqual(stats["train"] + stats["val"], 6)
            self.assertGreater(stats["annotations"], 0)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_extract_dataset_zip_nested_folder(self) -> None:
        tmp_dir = Path(tempfile.mkdtemp())
        try:
            nested_raw = tmp_dir / "src_raw"
            generate_demo_dataset(raw_dir=nested_raw, num_images=2, seed=1)
            zip_path = tmp_dir / "kaggle_ppe.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                for p in nested_raw.rglob("*"):
                    if p.is_file():
                        zf.write(p, Path("hard-hat-detection") / p.relative_to(nested_raw))

            dest_raw = tmp_dir / "dest_raw"
            fmt = extract_dataset_zip(zip_path=zip_path, raw_dir=dest_raw)
            self.assertEqual(fmt, "voc")
            self.assertTrue((dest_raw / "images").is_dir())
            self.assertTrue((dest_raw / "annotations").is_dir())
            self.assertEqual(len(list((dest_raw / "annotations").glob("*.xml"))), 2)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_extract_and_filter_yolo_3class_zip(self) -> None:
        import cv2
        import yaml

        tmp_dir = Path(tempfile.mkdtemp())
        try:
            src_yolo = tmp_dir / "src_yolo"
            for sp in ("train", "valid"):
                (src_yolo / sp / "images").mkdir(parents=True)
                (src_yolo / sp / "labels").mkdir(parents=True)
                cv2.imwrite(str(src_yolo / sp / "images" / "img1.jpg"), np.zeros((480, 640, 3), dtype=np.uint8))
                # Classes source : 0=Hardhat, 1=Safety Cone (à ignorer), 2=Safety Vest, 3=Person
                (src_yolo / sp / "labels" / "img1.txt").write_text(
                    "0 0.5 0.2 0.1 0.1\n1 0.8 0.8 0.1 0.1\n2 0.5 0.5 0.2 0.3\n3 0.5 0.5 0.3 0.8\n",
                    encoding="utf-8",
                )
            (src_yolo / "data.yaml").write_text(
                yaml.safe_dump({"names": ["Hardhat", "Safety Cone", "Safety Vest", "Person"]}),
                encoding="utf-8",
            )

            zip_path = tmp_dir / "roboflow_ppe.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                for p in src_yolo.rglob("*"):
                    if p.is_file():
                        zf.write(p, p.relative_to(src_yolo))

            dest_raw = tmp_dir / "dest_raw"
            fmt = extract_dataset_zip(zip_path=zip_path, raw_dir=dest_raw)
            self.assertEqual(fmt, "yolo")

            out_yolo = tmp_dir / "out_yolo"
            stats = convert_yolo_raw_to_3classes(
                raw_dir=dest_raw,
                output_dir=out_yolo,
                target_size=416,
                yaml_path=tmp_dir / "ppe.yaml",
            )
            self.assertEqual(stats["train"], 1)
            self.assertEqual(stats["val"], 1)
            # 3 classes conservées par image (Safety Cone ignoré) -> 6 annotations
            self.assertEqual(stats["annotations"], 6)
            lbl_lines = (out_yolo / "labels" / "train" / "img1.txt").read_text(encoding="utf-8").splitlines()
            cls_ids = [int(line.split()[0]) for line in lbl_lines]
            self.assertEqual(cls_ids, [0, 1, 2])
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


class TestComplianceLogic(unittest.TestCase):
    def test_compliant_and_non_compliant_workers(self) -> None:
        detections = [
            # Travailleur 1 : conforme (casque + gilet)
            Detection("person", 0.92, (50, 50, 150, 300)),
            Detection("helmet", 0.89, (75, 48, 125, 90)),
            Detection("vest", 0.87, (65, 115, 135, 210)),
            # Travailleur 2 : sans casque ni gilet
            Detection("person", 0.88, (220, 60, 320, 310)),
        ]
        report = evaluate_compliance(detections, require_vest=True)
        self.assertEqual(report.total_persons, 2)
        self.assertEqual(report.compliant_count, 1)
        self.assertEqual(report.non_compliant_count, 1)
        self.assertEqual(report.workers[0].status, "CONFORME")
        self.assertEqual(report.workers[1].status, "NON_CONFORME")
        self.assertEqual(report.workers[1].missing_items, ["casque", "gilet"])

    def test_two_class_mode_helmet_only(self) -> None:
        detections = [
            Detection("person", 0.90, (50, 50, 150, 300)),
            Detection("helmet", 0.85, (75, 48, 125, 90)),
        ]
        report = evaluate_compliance(detections, require_vest=False)
        self.assertEqual(report.compliant_count, 1)
        self.assertEqual(report.workers[0].status, "CONFORME")

    def test_kaggle_head_and_helmet_without_person_boxes(self) -> None:
        detections = [
            Detection("helmet", 0.91, (40, 40, 90, 85)),
            Detection("head", 0.86, (150, 45, 195, 90)),
        ]
        report = evaluate_compliance(detections, require_vest=False)
        self.assertEqual(report.total_persons, 2)
        self.assertEqual(report.compliant_count, 1)
        self.assertEqual(report.non_compliant_count, 1)
        self.assertEqual(report.workers[0].status, "CONFORME")
        self.assertEqual(report.workers[1].status, "NON_CONFORME")
        self.assertEqual(report.workers[1].missing_items, ["casque"])

    def test_helmet_with_hsv_vest_detection(self) -> None:
        import cv2

        img = np.full((416, 416, 3), 80, dtype=np.uint8)
        # Travailleur 1 : casque + gilet jaune/vert fluo sous le casque
        cv2.rectangle(img, (80, 125), (160, 220), (0, 240, 210), -1)
        # Travailleur 2 : casque + t-shirt bleu sombre (pas de gilet)
        cv2.rectangle(img, (260, 125), (340, 220), (130, 50, 40), -1)

        base_dets = [
            Detection("helmet", 0.92, (100, 80, 140, 115)),
            Detection("helmet", 0.90, (280, 80, 320, 115)),
        ]
        vest_dets = detect_hivis_vests_in_rois(img, base_dets)
        self.assertEqual(len(vest_dets), 1)

        report = evaluate_compliance(base_dets + vest_dets, require_vest=True)
        self.assertEqual(report.total_persons, 2)
        self.assertEqual(report.compliant_count, 1)
        self.assertEqual(report.non_compliant_count, 1)
        self.assertEqual(report.workers[0].status, "CONFORME")
        self.assertEqual(report.workers[1].status, "NON_CONFORME")
        self.assertEqual(report.workers[1].missing_items, ["gilet"])


class TestYOLOv8Integration(unittest.TestCase):
    def test_feature_extractor_and_cpu_inference(self) -> None:
        self.assertTrue(PRETRAINED_YOLO_PATH.exists(), "yolov8n.pt manquant dans models/")
        img = np.full((480, 640, 3), 180, dtype=np.uint8)

        extractor = YOLOv8FeatureExtractor(weights_path=PRETRAINED_YOLO_PATH, device="cpu")
        pre_img, fmaps = extractor.extract_from_image(img, target_size=416)
        self.assertEqual(pre_img.shape, (416, 416, 3))
        self.assertIn("P3_stride8_C2f", fmaps)
        self.assertIn("P4_stride16_C2f", fmaps)
        self.assertIn("P5_stride32_SPPF", fmaps)
        self.assertEqual(fmaps["P3_stride8_C2f"].shape[2:], (52, 52))
        self.assertEqual(fmaps["P4_stride16_C2f"].shape[2:], (26, 26))
        self.assertEqual(fmaps["P5_stride32_SPPF"].shape[2:], (13, 13))

        engine = PPEInferenceEngine(weights_path=PRETRAINED_YOLO_PATH)
        out = engine.predict_image(img, preprocess_letterbox=True)
        self.assertEqual(out["annotated_image"].shape, (416, 416, 3))
        self.assertGreater(out["inference_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
