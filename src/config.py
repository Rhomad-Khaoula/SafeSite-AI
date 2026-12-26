"""Configuration centralisée du projet de détection d'EPI (PPE Detection)."""

from pathlib import Path

# Répertoires principaux
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PREPROCESSED_DIR = DATA_DIR / "preprocessed_416"
YOLO_DATASET_DIR = DATA_DIR / "yolo_ppe_dataset"
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Poids par défaut
PRETRAINED_YOLO_PATH = MODELS_DIR / "yolov8n.pt"
FINETUNED_YOLO_PATH = MODELS_DIR / "best_ppe.pt"
DATASET_YAML_PATH = CONFIGS_DIR / "ppe_dataset.yaml"

# Phase 1 : Prétraitement 416x416
IMG_SIZE = 416
LETTERBOX_COLOR = (114, 114, 114)

# Phase 3 : Classes cibles (3 classes EPI)
CLASS_NAMES = {
    0: "helmet",
    1: "vest",
    2: "person",
}

# Profil natif du dataset Kaggle "Hard Hat Workers" (helmet, head sans casque, person)
KAGGLE_CLASS_NAMES = {
    0: "helmet",
    1: "head",
    2: "person",
}

# Alias acceptés lors de la conversion Pascal VOC
VOC_CLASS_MAP = {
    "helmet": 0,
    "hardhat": 0,
    "hard_hat": 0,
    "casque": 0,
    "vest": 1,
    "safety_vest": 1,
    "gilet": 1,
    "person": 2,
    "worker": 2,
    "personne": 2,
}

KAGGLE_VOC_CLASS_MAP = {
    "helmet": 0,
    "hardhat": 0,
    "hard_hat": 0,
    "casque": 0,
    "head": 1,
    "no_helmet": 1,
    "person": 2,
    "worker": 2,
    "personne": 2,
}

# Couleurs BGR pour l'affichage OpenCV
CLASS_COLORS_BGR = {
    "helmet": (0, 215, 255),   # Jaune / Or
    "vest": (0, 165, 255),     # Orange haute visibilité
    "person": (255, 180, 0),   # Bleu clair
    "head": (0, 0, 255),       # Rouge (tête sans casque)
}

STATUS_COLORS_BGR = {
    "CONFORME": (40, 180, 40),          # Vert
    "NON_CONFORME": (30, 30, 230),      # Rouge
    "INDETERMINE": (0, 180, 230),       # Ambre
}

# Phase 4 : Paramètres d'inférence et de conformité
DEFAULT_CONF_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.45
HEAD_REGION_RATIO = 0.40   # 40 % supérieurs de la boîte personne = zone tête/casque
TORSO_TOP_RATIO = 0.20     # 20 % à 75 % de la hauteur = zone torse/gilet
TORSO_BOTTOM_RATIO = 0.75
MIN_OVERLAP_RATIO = 0.15   # Chevauchement minimal avec la zone dédiée
