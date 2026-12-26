"""Phase 2 : Extraction de caractéristiques convolutionnelles via YOLOv8-nano pré-entraîné."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import matplotlib
import numpy as np
import torch
from ultralytics import YOLO

from .config import IMG_SIZE, OUTPUTS_DIR, PRETRAINED_YOLO_PATH
from .preprocessing import image_to_tensor_array, letterbox_resize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class ExtractedFeatureMap:
    """Représente une carte de caractéristiques extraite d'une couche du backbone."""

    layer_name: str
    layer_index: int
    tensor: torch.Tensor  # shape (1, C, H, W)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.tensor.shape)


class YOLOv8FeatureExtractor:
    """Extrait les cartes de caractéristiques multi-échelles du backbone YOLOv8-nano.

    Par défaut, capture les sorties P3 (stride 8, couche 4), P4 (stride 16, couche 6)
    et P5 (stride 32, couche 9 - SPPF) du backbone CSPDarknet de YOLOv8n.
    """

    DEFAULT_LAYERS = {
        4: "P3_stride8_C2f",
        6: "P4_stride16_C2f",
        9: "P5_stride32_SPPF",
    }

    def __init__(
        self,
        weights_path: Path = PRETRAINED_YOLO_PATH,
        layer_indices: Optional[Sequence[int]] = None,
        device: str = "cpu",
    ) -> None:
        self.weights_path = Path(weights_path)
        self.device = device
        self.yolo = YOLO(str(self.weights_path))
        self.nn_model = self.yolo.model.to(self.device)
        self.nn_model.eval()

        total_layers = len(self.nn_model.model)
        if layer_indices is None:
            self.layer_map = {
                idx: name for idx, name in self.DEFAULT_LAYERS.items() if idx < total_layers
            }
        else:
            self.layer_map = {
                idx: f"layer_{idx}" for idx in layer_indices if 0 <= idx < total_layers
            }

        if not self.layer_map:
            raise ValueError("Aucune couche valide sélectionnée pour l'extraction de features.")

    def extract_from_image(
        self,
        image_bgr: np.ndarray,
        target_size: int = IMG_SIZE,
    ) -> tuple[np.ndarray, Dict[str, ExtractedFeatureMap]]:
        """Prétraite l'image en 416x416 et extrait les feature maps via forward hooks."""
        preprocessed, _ = letterbox_resize(image_bgr, target_size=target_size)
        tensor_np = image_to_tensor_array(preprocessed)
        tensor_pt = torch.from_numpy(tensor_np).to(self.device)

        captured: Dict[str, ExtractedFeatureMap] = {}
        hooks = []

        def _make_hook(layer_idx: int, layer_name: str):
            def _hook(_module, _inp, output):
                out_tensor = output[0] if isinstance(output, (tuple, list)) else output
                captured[layer_name] = ExtractedFeatureMap(
                    layer_name=layer_name,
                    layer_index=layer_idx,
                    tensor=out_tensor.detach().cpu(),
                )

            return _hook

        for idx, name in self.layer_map.items():
            hooks.append(self.nn_model.model[idx].register_forward_hook(_make_hook(idx, name)))

        try:
            with torch.no_grad():
                _ = self.nn_model(tensor_pt)
        finally:
            for hook in hooks:
                hook.remove()

        return preprocessed, captured

    @staticmethod
    def save_feature_visualizations(
        preprocessed_bgr: np.ndarray,
        feature_maps: Dict[str, ExtractedFeatureMap],
        output_dir: Path,
        prefix: str = "sample",
        max_channels: int = 8,
    ) -> List[Path]:
        """Génère et sauvegarde des planches visuelles des cartes de caractéristiques."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: List[Path] = []

        rgb_img = cv2.cvtColor(preprocessed_bgr, cv2.COLOR_BGR2RGB)
        h_img, w_img = rgb_img.shape[:2]

        # 1. Comparaison multi-échelles (overlay d'activation moyenne sur l'image 416x416)
        n_maps = len(feature_maps)
        fig, axes = plt.subplots(1, n_maps + 1, figsize=(4 * (n_maps + 1), 4))
        if n_maps == 0:
            plt.close(fig)
            return saved_paths

        axes[0].imshow(rgb_img)
        axes[0].set_title(f"Entrée {w_img}x{h_img}")
        axes[0].axis("off")

        for col, (name, fmap) in enumerate(feature_maps.items(), start=1):
            mean_act = fmap.tensor[0].abs().mean(dim=0).numpy()
            norm_act = (mean_act - mean_act.min()) / (mean_act.max() - mean_act.min() + 1e-8)
            resized_act = cv2.resize(norm_act, (w_img, h_img), interpolation=cv2.INTER_CUBIC)
            axes[col].imshow(rgb_img)
            axes[col].imshow(resized_act, cmap="jet", alpha=0.45)
            _, c, fh, fw = fmap.shape
            axes[col].set_title(f"{name}\n({c}x{fh}x{fw})")
            axes[col].axis("off")

        fig.tight_layout()
        overview_path = output_dir / f"{prefix}_feature_overview.png"
        fig.savefig(overview_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(overview_path)

        # 2. Grille de canaux individuels pour la première couche (P3)
        first_name, first_fmap = next(iter(feature_maps.items()))
        n_ch = min(max_channels, first_fmap.shape[1])
        cols = 4
        rows = (n_ch + cols - 1) // cols
        fig_ch, axes_ch = plt.subplots(rows, cols, figsize=(10, 2.5 * rows))
        axes_flat = np.atleast_1d(axes_ch).ravel()

        for ch_idx in range(len(axes_flat)):
            ax = axes_flat[ch_idx]
            if ch_idx < n_ch:
                ch_map = first_fmap.tensor[0, ch_idx].numpy()
                ax.imshow(ch_map, cmap="viridis")
                ax.set_title(f"Canal {ch_idx}")
            ax.axis("off")

        fig_ch.suptitle(f"Cartes convolutionnelles - {first_name}", fontsize=11)
        fig_ch.tight_layout()
        channels_path = output_dir / f"{prefix}_channels.png"
        fig_ch.savefig(channels_path, dpi=150, bbox_inches="tight")
        plt.close(fig_ch)
        saved_paths.append(channels_path)

        return saved_paths


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2 : Extraction de caractéristiques convolutionnelles YOLOv8-nano."
    )
    parser.add_argument("--image", type=Path, required=True, help="Chemin vers une image.")
    parser.add_argument("--weights", type=Path, default=PRETRAINED_YOLO_PATH, help="Poids YOLOv8n.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR / "feature_maps",
        help="Dossier de sortie des visualisations.",
    )
    args = parser.parse_args(argv)

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Impossible de lire l'image : {args.image}")

    extractor = YOLOv8FeatureExtractor(weights_path=args.weights, device="cpu")
    preprocessed, fmaps = extractor.extract_from_image(image)
    saved = extractor.save_feature_visualizations(
        preprocessed, fmaps, output_dir=args.output_dir, prefix=args.image.stem
    )

    print("[Phase 2] Cartes de caractéristiques extraites :")
    for name, fmap in fmaps.items():
        print(f"  - {name} (couche {fmap.layer_index}) : shape={fmap.shape}")
    for path in saved:
        print(f"  -> Visualisation enregistrée : {path}")


if __name__ == "__main__":
    main()
