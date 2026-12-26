"""Phase 1 : Prétraitement des images (redimensionnement 416x416, normalisation, letterbox)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

from .config import IMG_SIZE, LETTERBOX_COLOR, PREPROCESSED_DIR

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class LetterboxMetadata:
    """Métadonnées géométriques du redimensionnement letterbox."""

    original_shape: Tuple[int, int]  # (height, width)
    target_size: int
    scale: float
    pad_left: int
    pad_top: int


def letterbox_resize(
    image: np.ndarray,
    target_size: int = IMG_SIZE,
    color: Tuple[int, int, int] = LETTERBOX_COLOR,
) -> Tuple[np.ndarray, LetterboxMetadata]:
    """Redimensionne une image BGR vers (target_size, target_size) sans déformation.

    Conserve le ratio largeur/hauteur et complète les bords avec un padding uniforme.
    """
    if image is None or image.size == 0:
        raise ValueError("L'image fournie est vide ou invalide.")

    orig_h, orig_w = image.shape[:2]
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=color,
    )

    meta = LetterboxMetadata(
        original_shape=(orig_h, orig_w),
        target_size=target_size,
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
    )
    return padded, meta


def direct_resize(image: np.ndarray, target_size: int = IMG_SIZE) -> np.ndarray:
    """Redimensionnement direct (sans padding) vers (target_size, target_size)."""
    if image is None or image.size == 0:
        raise ValueError("L'image fournie est vide ou invalide.")
    return cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LINEAR)


def image_to_tensor_array(image_bgr: np.ndarray) -> np.ndarray:
    """Convertit une image BGR uint8 (H, W, 3) en tableau RGB float32 normalisé (1, 3, H, W)."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 255.0
    chw = np.transpose(normalized, (2, 0, 1))
    return np.expand_dims(chw, axis=0)


def transform_bbox_letterbox(
    bbox_xyxy: Tuple[float, float, float, float],
    meta: LetterboxMetadata,
) -> Tuple[float, float, float, float]:
    """Projette une boîte (x1, y1, x2, y2) de l'image originale vers l'image letterbox 416x416."""
    x1, y1, x2, y2 = bbox_xyxy
    return (
        x1 * meta.scale + meta.pad_left,
        y1 * meta.scale + meta.pad_top,
        x2 * meta.scale + meta.pad_left,
        y2 * meta.scale + meta.pad_top,
    )


def iter_images(directory: Path) -> Iterable[Path]:
    """Itère de manière triée sur les fichiers images d'un répertoire."""
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            yield path


def preprocess_directory(
    input_dir: Path,
    output_dir: Path = PREPROCESSED_DIR,
    target_size: int = IMG_SIZE,
    keep_aspect_ratio: bool = True,
) -> int:
    """Prétraite toutes les images d'un dossier en 416x416 et les sauvegarde."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Dossier d'entrée introuvable : {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    for img_path in iter_images(input_dir):
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        if keep_aspect_ratio:
            processed, _ = letterbox_resize(image, target_size=target_size)
        else:
            processed = direct_resize(image, target_size=target_size)

        out_path = output_dir / f"{img_path.stem}.jpg"
        cv2.imwrite(str(out_path), processed)
        count += 1

    return count


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 1 : Prétraitement d'images en 416x416.")
    parser.add_argument("--input", type=Path, required=True, help="Dossier d'images brutes.")
    parser.add_argument("--output", type=Path, default=PREPROCESSED_DIR, help="Dossier de sortie.")
    parser.add_argument("--size", type=int, default=IMG_SIZE, help="Résolution cible (défaut: 416).")
    parser.add_argument(
        "--stretch",
        action="store_true",
        help="Redimensionner sans conserver le ratio (désactive le letterbox).",
    )
    args = parser.parse_args(argv)

    processed = preprocess_directory(
        input_dir=args.input,
        output_dir=args.output,
        target_size=args.size,
        keep_aspect_ratio=not args.stretch,
    )
    print(f"[Phase 1] {processed} image(s) prétraitée(s) en {args.size}x{args.size} -> {args.output}")


if __name__ == "__main__":
    main()
