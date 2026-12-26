# SafeSite AI — frontend

Interface React, TypeScript, Vite, Tailwind CSS, Recharts et React Router pour l’API FastAPI locale.

## Lancer

Démarrez PostgreSQL SafeSite et le backend (voir `../backend/README.md`), puis :

```powershell
cd C:\Users\khawl\Documents\Learning\projet\ppe_detection\frontend
npm install
npm run dev
```

Ouvrez `http://127.0.0.1:5173`. L’URL API par défaut est `http://127.0.0.1:8000/api`. Elle peut être remplacée via `VITE_API_URL` dans un fichier `.env.local`.

La première connexion configure le compte administrateur. Le JWT est gardé en `sessionStorage` et envoyé en Bearer à l’API. L’accès reste fermé quand le jeton manque ou expire.

## Pages alimentées par l’API

- Dashboard et statistiques depuis les analyses PostgreSQL.
- Détection image avec sélection du site, image annotée, boîtes, confiances et statuts « Conforme » / « À vérifier ».
- Webcam locale avec boutons Démarrer/Arrêter, IDs ByteTrack, nombre unique par session et alertes. Le navigateur n’ouvre la webcam qu’après un clic ; le microphone est désactivé.
- Gestion CRUD des sites et désactivation sans perte d’historique.
- Historique filtrable et aperçu de l’image annotée.
- Alertes filtrables et marquage comme vérifiées.
- Rapports CSV/PDF téléchargés depuis le backend.
- Gestion des utilisateurs et rôles réservée aux administrateurs.

Les pages vidéo, upload vidéo et caméra IP/RTSP ne sont pas proposées. Les frames caméra sont envoyées localement une par une ; le backend n’enregistre aucune séquence vidéo.

## Vérification

```powershell
npm run build
```