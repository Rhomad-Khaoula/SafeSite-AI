# SafeSite AI — backend local

API FastAPI, PostgreSQL dédié, SQLAlchemy/Alembic et modèle YOLO existant. Cette application ne modifie pas le checkpoint, Streamlit, sa base SQLite, les datasets ou les notebooks.

## Démarrage Windows

Dans `backend/`, créez l’environnement isolé et installez les dépendances si ce n’est pas déjà fait :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Initialisez le cluster PostgreSQL SafeSite une seule fois. Le script refuse d’écraser un répertoire de données ou un `.env` déjà présent. Il crée un cluster isolé dans `backend/postgres_data`, écoute uniquement sur `127.0.0.1:5433` et écrit ses identifiants aléatoires dans `backend/.env` (ignoré par Git) :

```powershell
.\scripts\setup_local_postgres.ps1
```

Pour les démarrages suivants, puis lancer les migrations et l’API :

```powershell
.\scripts\start_local_postgres.ps1
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Arrêt propre du cluster SafeSite : ` .\scripts\stop_local_postgres.ps1 `. Le service PostgreSQL existant sur le port 5432 n’est pas utilisé ni modifié. Les migrations sont additives ; aucun `downgrade` automatique ne peut supprimer l’historique.

La première visite de `http://127.0.0.1:5173/login` permet de créer le seul compte administrateur initial. Choisissez votre adresse et un mot de passe d’au moins 10 caractères. Aucun compte ou mot de passe par défaut n’est créé.

## Fonctionnalités API

- `GET /api/health` : état de l’API et de PostgreSQL.
- `GET /api/auth/setup-status`, `POST /api/auth/bootstrap`, `POST /api/auth/login`, `GET /api/auth/me` : JWT, hachage Argon2, rôles `admin` et `operator`.
- `GET/POST/PATCH/DELETE /api/sites` : sites. La suppression est refusée si l’historique en dépend ; désactivez le site pour préserver les données.
- `POST /api/detection/image` : inférence image, scores, boîtes XYXY, associations personne/EPI, image JPEG annotée et enregistrement dans l’historique.
- `POST /api/camera/sessions`, `/api/camera/sessions/{id}/frame`, `/api/camera/sessions/{id}/stop` : frames JPEG de la webcam locale, ByteTrack et comptage unique par session. Les frames ne sont pas conservées.
- `GET /api/history` : analyses et résultats. `GET /api/history/{id}/annotated` : image annotée protégée par JWT.
- `GET /api/alerts`, `PATCH /api/alerts/{id}/verify` : alertes et revue.
- `GET /api/dashboard/summary` : agrégats réels depuis PostgreSQL.
- `GET /api/reports/analyses.csv` et `/api/reports/analyses.pdf` : exports réels.
- `GET /api/model/info` : nom, classes, appareil et état du modèle.

La logique de conformité associe spatialement `Person`, `Hardhat` et `Safety Vest`. Seuls les deux équipements associés donnent le statut « Conforme » ; sinon le dossier passe « À vérifier ». Aucune classe d’absence d’EPI ni violation automatique n’est produite.

Les frames webcam sont envoyées à l’API locale pour l’inférence, mais ne sont ni enregistrées en vidéo ni conservées comme fichiers. Il n’existe aucun endpoint d’upload vidéo ou de caméra IP/RTSP. Une session conserve des compteurs, IDs suivis, dernière frame en JSON et alertes.

Les images annotées sont conservées dans `backend/storage/analyses/` pour l’historique et les téléchargements. Aucun fichier source n’est conservé.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Les tests utilisent une base SQLite **en mémoire** isolée dans le processus de test et l’image test du dataset en lecture seule ; ils couvrent auth/RBAC, sites, inférence réelle YOLO, persistance et lecture des résultats, association EPI, alertes, tracking deux frames, dashboard, exports CSV/PDF et validation. La base SQLite de l’application Streamlit n’est pas ouverte par ces tests.

`backend/.env.example` documente les variables ; le script de cluster crée `backend/.env` sans afficher les secrets.