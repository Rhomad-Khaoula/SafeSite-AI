# SafeVision PPE ? Sujet 17

## SafeSite AI — application web locale

Le projet inclut une interface Streamlit connectée aux vrais poids YOLO, avec tableau de bord, détection d'images et de vidéos, analyse de conformité, statistiques, historique SQLite et exports PDF/CSV.

Le modèle téléchargé depuis Drive est utilisé automatiquement s'il existe à `outputs/SafeVision_rapatrie/best_ppe_yolov8n_416.pt`. Sinon, l'application essaie `models/best_ppe.pt`, puis `outputs/training/yolov8n_ppe/weights/best.pt`. Le chemin peut aussi être modifié dans les paramètres du modèle de chaque page.

Lancement (PowerShell, depuis le dossier du projet) :

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

La base des analyses est créée dans `database/safesite.db`; les images importées sont placées dans `uploads/`, les résultats annotés dans `outputs/safesite/` et les PDF dans `outputs/reports/`. Les vidéos sont traitées image par image avec un pas configurable pour limiter le coût mémoire/CPU.

Les alertes de conformité servent à attirer l'attention et doivent être vérifiées visuellement avant une décision de sécurité.

D?tection d??quipements de protection sur le dataset **PPE-Dataset** fourni : casque, personne et gilet haute visibilit?. Le pipeline convertit les images en 416?416 (letterbox), ajuste les bo?tes, entra?ne YOLOv8-nano et permet une inf?rence CPU avec rapport de conformit?.

## Contenu

- `data/PPE-Dataset.zip` : archive fournie. Elle contient 2 603 images train, 114 validation et 82 test, avec les classes source `Hardhat`, `Person`, `Safety Vest`.
- `SafeVision_AI_Training.ipynb` : notebook local adapt? au projet; `SafeVision_AI_Training_original.ipynb` conserve le notebook re?u.
- `src/dataset_utils.py` : extraction, remappage des classes, pr?traitement et conversion YOLO; le split test est conserv?.
- `src/train.py` : fine-tuning YOLOv8n.
- `src/inference.py` et `src/compliance.py` : pr?diction CPU, bo?tes et conformit? casque/gilet par personne.
- `src/feature_extractor.py` : visualisation de cartes de caract?ristiques convolutionnelles.

## Installation (Windows PowerShell)

Depuis le dossier `ppe_detection` :

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Pr?parer les donn?es

L?archive est d?j? incluse. Pour extraire et pr?parer les trois splits en 416?416 :

```powershell
python -m src.dataset_utils --zip data/PPE-Dataset.zip
```

La commande cr?e `data/raw/`, `data/yolo_ppe_dataset/` et r?g?n?re `configs/ppe_dataset.yaml` avec le chemin de ce checkout.

## Entra?ner

Le mod?le de d?part est `models/yolov8n.pt`. Entra?nement CPU conseill? pour une premi?re ex?cution :

```powershell
python -m src.train --data configs/ppe_dataset.yaml --weights models/yolov8n.pt --epochs 30 --batch 4 --imgsz 416 --device cpu
```

Les poids du meilleur epoch sont copi?s vers `models/best_ppe.pt`; les journaux et courbes sont enregistr?s dans `outputs/training/`. Le temps CPU peut ?tre long sur 2 603 images. Pour acc?l?rer, utilisez `--device 0` si CUDA est configur?.

## ?valuer et inf?rer

```powershell
python -m src.inference --source data/yolo_ppe_dataset/images/test --weights models/best_ppe.pt --output-dir outputs/inference
```

Sur une image :

```powershell
python -m src.inference --source cheminers\image.jpg --weights models/best_ppe.pt
```

Webcam :

```powershell
python -m src.inference --source 0 --weights models/best_ppe.pt
```

L?inf?rence annot?e et `compliance_report.json` sont ?crits dans `outputs/inference/`. Le rapport indique pour chaque personne si casque et gilet ont ?t? associ?s. La d?tection et l?association restent d?pendantes de la qualit? du mod?le et des seuils.

## Pipeline complet

Pr?paration des donn?es puis fine-tuning et inf?rence CPU sur le split de validation :

```powershell
python -m src.app_pipeline --dataset-zip data/PPE-Dataset.zip --epochs 30 --batch 4
```

Ajouter `--skip-train` pour tester l?inf?rence sans fine-tuning (le poids de d?part COCO ne reconna?t toutefois pas les classes PPE sp?cialis?es).

## Choix de classes

Le fichier source ordonne les classes `Hardhat, Person, Safety Vest`. Le mapping projet est `helmet=0, vest=1, person=2`; les identifiants sont donc remapp?s avant apprentissage. Le mod?le peut d?tecter les trois cat?gories, mais la classe `person` est une bo?te de travailleur et le casque/gilet sont des bo?tes d??quipement distinctes, ce qui permet la v?rification de conformit?.


## Documents

Le rapport et la présentation sont dans le dossier rapport. Les notebooks et poids de YOLOv8n entraîné sont aussi présents.

Le dataset complet dépasse la limite standard GitHub de 100 Mo par fichier. Les environnements locaux, bases SQLite/PostgreSQL et secrets .env ne sont pas versionnés.
