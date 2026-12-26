"""Préparation du dataset PPE : conversion Pascal VOC (Kaggle Hard Hat Workers) -> YOLO et génération démo."""

from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from .config import (
    CLASS_NAMES,
    DATASET_YAML_PATH,
    IMG_SIZE,
    KAGGLE_CLASS_NAMES,
    KAGGLE_VOC_CLASS_MAP,
    RAW_DATA_DIR,
    VOC_CLASS_MAP,
    YOLO_DATASET_DIR,
)
from .preprocessing import letterbox_resize, transform_bbox_letterbox

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


@dataclass(frozen=True)
class YoloAnnotation:
    """Annotation au format YOLO normalisé."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_line(self) -> str:
        return f"{self.class_id} {self.x_center:.6f} {self.y_center:.6f} {self.width:.6f} {self.height:.6f}"


def parse_voc_xml(
    xml_path: Path,
    class_map: Dict[str, int] = VOC_CLASS_MAP,
) -> Tuple[str, int, int, List[Tuple[int, Tuple[float, float, float, float]]]]:
    """Lit un fichier Pascal VOC (.xml) du dataset Kaggle Hard Hat Workers.

    Retourne (filename, width, height, liste de (class_id, (xmin, ymin, xmax, ymax))).
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.findtext("filename", default=f"{xml_path.stem}.png")
    size_node = root.find("size")
    width = int(float(size_node.findtext("width", "0"))) if size_node is not None else 0
    height = int(float(size_node.findtext("height", "0"))) if size_node is not None else 0

    objects: List[Tuple[int, Tuple[float, float, float, float]]] = []
    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip().lower()
        if raw_name not in class_map:
            continue
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = float(bndbox.findtext("xmin", "0"))
        ymin = float(bndbox.findtext("ymin", "0"))
        xmax = float(bndbox.findtext("xmax", "0"))
        ymax = float(bndbox.findtext("ymax", "0"))
        if xmax > xmin and ymax > ymin:
            objects.append((class_map[raw_name], (xmin, ymin, xmax, ymax)))

    return filename, width, height, objects


def xyxy_to_yolo(
    bbox_xyxy: Tuple[float, float, float, float],
    img_width: int,
    img_height: int,
    class_id: int,
) -> YoloAnnotation:
    """Convertit (xmin, ymin, xmax, ymax) en coordonnées YOLO normalisées [0, 1]."""
    xmin, ymin, xmax, ymax = bbox_xyxy
    xmin = max(0.0, min(float(img_width), xmin))
    xmax = max(0.0, min(float(img_width), xmax))
    ymin = max(0.0, min(float(img_height), ymin))
    ymax = float(max(0.0, min(float(img_height), ymax)))

    xc = ((xmin + xmax) / 2.0) / img_width
    yc = ((ymin + ymax) / 2.0) / img_height
    w = (xmax - xmin) / img_width
    h = (ymax - ymin) / img_height
    return YoloAnnotation(class_id=class_id, x_center=xc, y_center=yc, width=w, height=h)


def find_image_for_xml(images_dir: Path, xml_path: Path, xml_filename: str) -> Optional[Path]:
    """Trouve le fichier image correspondant à une annotation XML."""
    candidate = images_dir / xml_filename
    if candidate.exists():
        return candidate
    for ext in IMAGE_EXTS:
        alt = images_dir / f"{xml_path.stem}{ext}"
        if alt.exists():
            return alt
    return None


def write_dataset_yaml(
    dataset_dir: Path,
    yaml_path: Path = DATASET_YAML_PATH,
    class_names: Optional[Dict[int, str]] = None,
) -> Path:
    """Écrit le fichier YAML de configuration YOLO pointant vers dataset_dir."""
    names = class_names if class_names is not None else CLASS_NAMES
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(names),
        "names": dict(names),
    }
    if (dataset_dir / "images" / "test").is_dir():
        payload["test"] = "images/test"
    with open(yaml_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False, allow_unicode=True)
    return yaml_path


def _resolve_class_profile(xml_files: List[Path], class_mode: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Détermine le mapping de classes ('ppe' vs 'kaggle') automatiquement ou explicitement."""
    if class_mode == "kaggle":
        return KAGGLE_VOC_CLASS_MAP, KAGGLE_CLASS_NAMES
    if class_mode == "ppe":
        return VOC_CLASS_MAP, CLASS_NAMES

    # Mode 'auto' : inspecte un échantillon de XML pour détecter 'head' (Kaggle) vs 'vest'
    sample_labels = set()
    for xml_path in xml_files[:50]:
        try:
            root = ET.parse(xml_path).getroot()
            for obj in root.findall("object"):
                name = (obj.findtext("name") or "").strip().lower()
                if name:
                    sample_labels.add(name)
        except ET.ParseError:
            continue

    if "head" in sample_labels and "vest" not in sample_labels:
        return KAGGLE_VOC_CLASS_MAP, KAGGLE_CLASS_NAMES
    return VOC_CLASS_MAP, CLASS_NAMES


def convert_voc_dataset_to_yolo(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = YOLO_DATASET_DIR,
    val_ratio: float = 0.2,
    target_size: int = IMG_SIZE,
    preprocess_416: bool = True,
    seed: int = 42,
    class_mode: str = "auto",
    yaml_path: Optional[Path] = DATASET_YAML_PATH,
) -> Dict[str, int]:
    """Convertit un dataset Pascal VOC (images/ + annotations/) au format YOLO train/val.

    Applique optionnellement le prétraitement 416x416 (letterbox) aux images et ajuste les boîtes.
    """
    images_dir = raw_dir / "images"
    annotations_dir = raw_dir / "annotations"
    if not images_dir.exists() or not annotations_dir.exists():
        raise FileNotFoundError(
            f"Le dataset brut doit contenir 'images/' et 'annotations/' dans : {raw_dir}"
        )

    xml_files = sorted(annotations_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"Aucun fichier .xml trouvé dans : {annotations_dir}")

    class_map, class_names = _resolve_class_profile(xml_files, class_mode=class_mode)

    # Nettoie un éventuel ancien split (ex: images démo précédentes)
    for sub in ("images", "labels"):
        sub_path = output_dir / sub
        if sub_path.exists():
            shutil.rmtree(sub_path)

    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    shuffled = list(xml_files)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_ratio))) if len(shuffled) > 1 else 0

    stats = {"train": 0, "val": 0, "annotations": 0}

    for idx, xml_path in enumerate(shuffled):
        split = "val" if idx < val_count else "train"
        filename, xml_w, xml_h, objects = parse_voc_xml(xml_path, class_map=class_map)
        img_path = find_image_for_xml(images_dir, xml_path, filename)
        if img_path is None:
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            continue

        orig_h, orig_w = image.shape[:2]
        if xml_w <= 0 or xml_h <= 0:
            xml_w, xml_h = orig_w, orig_h

        out_img_path = output_dir / "images" / split / f"{xml_path.stem}.jpg"
        out_lbl_path = output_dir / "labels" / split / f"{xml_path.stem}.txt"

        yolo_lines: List[str] = []
        if preprocess_416:
            processed, meta = letterbox_resize(image, target_size=target_size)
            cv2.imwrite(str(out_img_path), processed)
            for class_id, box in objects:
                new_box = transform_bbox_letterbox(box, meta)
                ann = xyxy_to_yolo(new_box, target_size, target_size, class_id)
                yolo_lines.append(ann.to_line())
        else:
            shutil.copy2(img_path, out_img_path)
            for class_id, box in objects:
                ann = xyxy_to_yolo(box, xml_w, xml_h, class_id)
                yolo_lines.append(ann.to_line())

        out_lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        stats[split] += 1
        stats["annotations"] += len(yolo_lines)

    if yaml_path is not None:
        write_dataset_yaml(output_dir, yaml_path=yaml_path, class_names=class_names)
    return stats


def _create_voc_xml(
    xml_path: Path,
    image_filename: str,
    width: int,
    height: int,
    objects: List[Tuple[str, Tuple[int, int, int, int]]],
) -> None:
    """Génère un fichier d'annotation Pascal VOC compatible avec le format Kaggle."""
    annotation = ET.Element("annotation")
    ET.SubElement(annotation, "filename").text = image_filename
    size = ET.SubElement(annotation, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = "3"

    for name, (xmin, ymin, xmax, ymax) in objects:
        obj = ET.SubElement(annotation, "object")
        ET.SubElement(obj, "name").text = name
        bndbox = ET.SubElement(obj, "bndbox")
        ET.SubElement(bndbox, "xmin").text = str(xmin)
        ET.SubElement(bndbox, "ymin").text = str(ymin)
        ET.SubElement(bndbox, "xmax").text = str(xmax)
        ET.SubElement(bndbox, "ymax").text = str(ymax)

    tree = ET.ElementTree(annotation)
    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def _draw_synthetic_worker(
    canvas: np.ndarray,
    cx: int,
    top_y: int,
    scale: float,
    has_helmet: bool,
    has_vest: bool,
    rng: random.Random,
) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    """Dessine un travailleur stylisé (avec/sans casque, avec/sans gilet) et renvoie ses boîtes."""
    h_img, w_img = canvas.shape[:2]
    head_r = int(20 * scale)
    head_cy = top_y + head_r + int(10 * scale)

    torso_w = int(66 * scale)
    torso_h = int(95 * scale)
    torso_x1 = cx - torso_w // 2
    torso_y1 = head_cy + head_r + int(4 * scale)
    torso_x2 = cx + torso_w // 2
    torso_y2 = torso_y1 + torso_h

    legs_h = int(75 * scale)
    person_x1 = max(2, torso_x1 - int(12 * scale))
    person_y1 = max(2, top_y)
    person_x2 = min(w_img - 2, torso_x2 + int(12 * scale))
    person_y2 = min(h_img - 2, torso_y2 + legs_h)

    # Corps / pantalon
    cv2.rectangle(canvas, (cx - torso_w // 3, torso_y2), (cx - 4, person_y2), (70, 70, 90), -1)
    cv2.rectangle(canvas, (cx + 4, torso_y2), (cx + torso_w // 3, person_y2), (70, 70, 90), -1)

    # T-shirt / veste de base
    shirt_color = (
        rng.randint(60, 120),
        rng.randint(70, 130),
        rng.randint(90, 150),
    )
    cv2.rectangle(canvas, (torso_x1, torso_y1), (torso_x2, torso_y2), shirt_color, -1)

    # Bras
    arm_w = int(14 * scale)
    cv2.rectangle(canvas, (torso_x1 - arm_w, torso_y1), (torso_x1, torso_y2 - 15), shirt_color, -1)
    cv2.rectangle(canvas, (torso_x2, torso_y1), (torso_x2 + arm_w, torso_y2 - 15), shirt_color, -1)

    # Tête
    cv2.circle(canvas, (cx, head_cy), head_r, (175, 195, 225), -1)
    cv2.circle(canvas, (cx, head_cy), head_r, (90, 90, 100), 1)

    boxes: List[Tuple[str, Tuple[int, int, int, int]]] = [
        ("person", (person_x1, person_y1, person_x2, person_y2))
    ]

    if has_helmet:
        helmet_color = (0, 210, 255) if rng.random() > 0.3 else (255, 255, 255)
        hx1 = max(2, cx - int(head_r * 1.25))
        hy1 = max(2, head_cy - int(head_r * 1.35))
        hx2 = min(w_img - 2, cx + int(head_r * 1.25))
        hy2 = min(h_img - 2, head_cy - int(head_r * 0.05))
        cv2.ellipse(
            canvas,
            (cx, head_cy - int(head_r * 0.25)),
            (int(head_r * 1.18), int(head_r * 0.95)),
            0,
            180,
            360,
            helmet_color,
            -1,
        )
        cv2.rectangle(canvas, (hx1, hy2 - 5), (hx2, hy2), helmet_color, -1)
        boxes.append(("helmet", (hx1, hy1, hx2, hy2)))

    if has_vest:
        vest_color = (0, 235, 190) if rng.random() > 0.4 else (0, 140, 255)
        vx1 = max(2, torso_x1 + 2)
        vy1 = max(2, torso_y1 + 4)
        vx2 = min(w_img - 2, torso_x2 - 2)
        vy2 = min(h_img - 2, torso_y2 - 6)
        cv2.rectangle(canvas, (vx1, vy1), (vx2, vy2), vest_color, -1)
        # Bandes réfléchissantes
        stripe_y1 = vy1 + int((vy2 - vy1) * 0.35)
        stripe_y2 = vy1 + int((vy2 - vy1) * 0.65)
        cv2.rectangle(canvas, (vx1, stripe_y1), (vx2, stripe_y1 + 6), (220, 230, 230), -1)
        cv2.rectangle(canvas, (vx1, stripe_y2), (vx2, stripe_y2 + 6), (220, 230, 230), -1)
        boxes.append(("vest", (vx1, vy1, vx2, vy2)))

    return boxes


def generate_demo_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    num_images: int = 24,
    seed: int = 42,
) -> Path:
    """Crée un jeu de données de démonstration au format Pascal VOC (images/ + annotations/).

    Permet de tester tout le pipeline (conversion, prétraitement 416x416, fine-tuning, inférence)
    sans avoir besoin de télécharger les 5000 images Kaggle au préalable.
    """
    images_dir = raw_dir / "images"
    annotations_dir = raw_dir / "annotations"
    images_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)

    for idx in range(num_images):
        width, height = 640, 480
        bg_val = rng.randint(155, 215)
        canvas = np.full((height, width, 3), (bg_val, bg_val - 5, bg_val - 12), dtype=np.uint8)
        # Sol de chantier stylisé
        cv2.rectangle(canvas, (0, 360), (width, height), (120, 125, 130), -1)
        cv2.line(canvas, (0, 360), (width, 360), (95, 100, 105), 2)

        n_workers = 1 if idx % 3 == 0 else 2
        all_boxes: List[Tuple[str, Tuple[int, int, int, int]]] = []
        centers = [320] if n_workers == 1 else [185, 455]

        for w_idx, base_cx in enumerate(centers):
            cx = base_cx + rng.randint(-20, 20)
            top_y = rng.randint(85, 135)
            scale = rng.uniform(0.9, 1.15)
            # Variété de cas : conforme, sans casque, sans gilet, aucun EPI
            scenario = (idx + w_idx) % 4
            has_helmet = scenario in (0, 1)
            has_vest = scenario in (0, 2)
            all_boxes.extend(
                _draw_synthetic_worker(canvas, cx, top_y, scale, has_helmet, has_vest, rng)
            )

        img_name = f"ppe_demo_{idx:03d}.png"
        xml_name = f"ppe_demo_{idx:03d}.xml"
        cv2.imwrite(str(images_dir / img_name), canvas)
        _create_voc_xml(annotations_dir / xml_name, img_name, width, height, all_boxes)

    return raw_dir


YOLO_3CLASS_ALIASES: Dict[str, int] = {
    "helmet": 0,
    "hardhat": 0,
    "hard_hat": 0,
    "hard-hat": 0,
    "safety_helmet": 0,
    "safety-helmet": 0,
    "casque": 0,
    "vest": 1,
    "safety_vest": 1,
    "safety-vest": 1,
    "reflective_vest": 1,
    "reflective-vest": 1,
    "reflective_jacket": 1,
    "reflective-jacket": 1,
    "hi_vis": 1,
    "gilet": 1,
    "person": 2,
    "worker": 2,
    "personne": 2,
}


def _normalize_label_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def _find_yolo_split_dirs(root: Path, split_candidates: Tuple[str, ...]) -> Optional[Tuple[Path, Path]]:
    """Recherche (images_dir, labels_dir) pour un split YOLO ('train' ou 'valid'/'val')."""
    for split_name in split_candidates:
        for candidate in root.rglob(split_name):
            if not candidate.is_dir():
                continue
            img_dir = candidate / "images"
            lbl_dir = candidate / "labels"
            if img_dir.is_dir() and lbl_dir.is_dir():
                return img_dir, lbl_dir
        # Autre structure YOLO courante : images/train + labels/train
        for img_parent in root.rglob("images"):
            if not img_parent.is_dir():
                continue
            img_dir = img_parent / split_name
            lbl_dir = img_parent.parent / "labels" / split_name
            if img_dir.is_dir() and lbl_dir.is_dir():
                return img_dir, lbl_dir
    return None


def convert_yolo_raw_to_3classes(
    raw_dir: Path,
    output_dir: Path = YOLO_DATASET_DIR,
    target_size: int = IMG_SIZE,
    yaml_path: Optional[Path] = DATASET_YAML_PATH,
) -> Dict[str, int]:
    """Convertit un dataset YOLO extrait (ex: Roboflow/Kaggle) vers nos 3 classes (helmet, vest, person) en 416x416."""
    data_yaml_path = next(raw_dir.rglob("data.yaml"), None)
    if data_yaml_path is None:
        raise FileNotFoundError(f"Fichier data.yaml introuvable dans {raw_dir}")

    with open(data_yaml_path, "r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh) or {}

    raw_names = raw_cfg.get("names", {})
    if isinstance(raw_names, list):
        src_id_to_name = {idx: str(name) for idx, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        src_id_to_name = {int(k): str(v) for k, v in raw_names.items()}
    else:
        raise ValueError("Format 'names' invalide dans data.yaml.")

    id_remap: Dict[int, int] = {}
    for src_id, raw_name in src_id_to_name.items():
        norm = _normalize_label_name(raw_name)
        if norm in YOLO_3CLASS_ALIASES:
            id_remap[src_id] = YOLO_3CLASS_ALIASES[norm]

    if not id_remap:
        raise ValueError(f"Aucune des classes cibles (helmet, vest, person) trouvée dans {src_id_to_name}")

    train_dirs = _find_yolo_split_dirs(raw_dir, ("train",))
    val_dirs = _find_yolo_split_dirs(raw_dir, ("valid", "val"))
    test_dirs = _find_yolo_split_dirs(raw_dir, ("test",))
    if train_dirs is None or val_dirs is None:
        raise FileNotFoundError(f"Dossiers train/ et valid/ (ou val/) introuvables dans {raw_dir}")

    for sub in ("images", "labels"):
        sub_path = output_dir / sub
        if sub_path.exists():
            shutil.rmtree(sub_path)

    stats = {"train": 0, "val": 0, "test": 0, "annotations": 0}
    splits = [("train", train_dirs), ("val", val_dirs)]
    if test_dirs is not None:
        splits.append(("test", test_dirs))
    for split, (src_img_dir, src_lbl_dir) in splits:
        dst_img_dir = output_dir / "images" / split
        dst_lbl_dir = output_dir / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(src_img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            orig_h, orig_w = image.shape[:2]
            processed, meta = letterbox_resize(image, target_size=target_size)

            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            yolo_lines: List[str] = []
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    src_cls = int(float(parts[0]))
                    if src_cls not in id_remap:
                        continue
                    xc, yc, bw, bh = [float(v) for v in parts[1:5]]
                    x1 = (xc - bw / 2.0) * orig_w
                    y1 = (yc - bh / 2.0) * orig_h
                    x2 = (xc + bw / 2.0) * orig_w
                    y2 = (yc + bh / 2.0) * orig_h
                    new_box = transform_bbox_letterbox((x1, y1, x2, y2), meta)
                    ann = xyxy_to_yolo(new_box, target_size, target_size, id_remap[src_cls])
                    yolo_lines.append(ann.to_line())

            cv2.imwrite(str(dst_img_dir / f"{img_path.stem}.jpg"), processed)
            (dst_lbl_dir / f"{img_path.stem}.txt").write_text(
                "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
                encoding="utf-8",
            )
            stats[split] += 1
            stats["annotations"] += len(yolo_lines)

    if yaml_path is not None:
        write_dataset_yaml(output_dir, yaml_path=yaml_path, class_names=CLASS_NAMES)
    return stats


def extract_dataset_zip(zip_path: Path, raw_dir: Path = RAW_DATA_DIR) -> str:
    """Extrait une archive .zip (Pascal VOC ou YOLO) dans raw_dir et retourne son format ('voc' ou 'yolo')."""
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive .zip introuvable : {zip_path}")

    raw_dir.mkdir(parents=True, exist_ok=True)
    extract_dir = raw_dir / "_imported"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        root = extract_dir.resolve()
        for member in zf.infolist():
            target = (extract_dir / member.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Chemin interdit dans l'archive ZIP : {member.filename}")
        zf.extractall(extract_dir)

    # Détecte d'abord le format YOLO (data.yaml)
    if next(extract_dir.rglob("data.yaml"), None) is not None:
        return "yolo"

    # Sinon format Pascal VOC (images/ + annotations/)
    if not ((extract_dir / "images").exists() and (extract_dir / "annotations").exists()):
        found_images = next((p for p in extract_dir.rglob("images") if p.is_dir()), None)
        found_ann = next((p for p in extract_dir.rglob("annotations") if p.is_dir()), None)
        if found_images is not None and found_ann is not None:
            shutil.move(str(found_images), str(extract_dir / "images"))
            shutil.move(str(found_ann), str(extract_dir / "annotations"))

    if not ((extract_dir / "images").exists() and (extract_dir / "annotations").exists()):
        raise FileNotFoundError(
            f"L'archive extraite dans {raw_dir} ne correspond ni à Pascal VOC ('images/' + 'annotations/') ni à YOLO ('data.yaml')."
        )
    return "voc"


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Préparation du dataset PPE (Pascal VOC ou YOLO .zip -> YOLO 416x416)."
    )
    parser.add_argument("--zip", type=Path, default=None, help="Chemin vers l'archive .zip téléchargée.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR, help="Dossier brut.")
    parser.add_argument("--output-dir", type=Path, default=YOLO_DATASET_DIR, help="Dossier YOLO de sortie.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Proportion validation (défaut: 0.2).")
    parser.add_argument("--size", type=int, default=IMG_SIZE, help="Taille letterbox (défaut: 416).")
    parser.add_argument(
        "--mode",
        choices=("auto", "kaggle", "ppe"),
        default="auto",
        help="Profil de classes : 'auto', 'kaggle' (helmet/head/person) ou 'ppe' (helmet/vest/person).",
    )
    parser.add_argument(
        "--generate-demo",
        action="store_true",
        help="Génère un mini dataset de démonstration avant la conversion YOLO.",
    )
    parser.add_argument("--demo-count", type=int, default=24, help="Nombre d'images démo à générer.")
    args = parser.parse_args(argv)

    dataset_format = "voc"
    source_dir = args.raw_dir
    if args.zip is not None:
        dataset_format = extract_dataset_zip(zip_path=args.zip, raw_dir=args.raw_dir)
        source_dir = args.raw_dir / "_imported"
        print(f"[Dataset] Archive ({dataset_format.upper()}) extraite dans {source_dir}")
    elif args.generate_demo:
        generate_demo_dataset(raw_dir=args.raw_dir, num_images=args.demo_count)
        print(f"[Dataset] {args.demo_count} images démo générées dans {args.raw_dir}")
    elif next(args.raw_dir.rglob("data.yaml"), None) is not None and not (args.raw_dir / "annotations").exists():
        dataset_format = "yolo"

    if dataset_format == "yolo":
        stats = convert_yolo_raw_to_3classes(
            raw_dir=source_dir,
            output_dir=args.output_dir,
            target_size=args.size,
        )
    else:
        stats = convert_voc_dataset_to_yolo(
            raw_dir=source_dir,
            output_dir=args.output_dir,
            val_ratio=args.val_ratio,
            target_size=args.size,
            preprocess_416=True,
            class_mode=args.mode,
        )
    print(
        f"[Dataset] Conversion terminée : {stats['train']} train, {stats['val']} val, "
        f"{stats.get('test', 0)} test, "
        f"{stats['annotations']} annotations -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
