"""SafeSite AI — application locale de surveillance de la sécurité des chantiers."""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch

from modules.database import AnalysisDatabase
from modules.report import create_pdf, report_row
from src.config import IMG_SIZE, OUTPUTS_DIR, PROJECT_ROOT
from src.inference import PPEInferenceEngine


APP_TITLE = "SafeSite AI"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
REPORTS_DIR = OUTPUTS_DIR / "reports"
DB_PATH = PROJECT_ROOT / "database" / "safesite.db"
DEFAULT_MODEL = PROJECT_ROOT / "outputs" / "SafeVision_rapatrie" / "best_ppe_yolov8n_416.pt"
if not DEFAULT_MODEL.is_file():
    DEFAULT_MODEL = PROJECT_ROOT / "models" / "best_ppe.pt"
if not DEFAULT_MODEL.is_file():
    DEFAULT_MODEL = PROJECT_ROOT / "outputs" / "training" / "yolov8n_ppe" / "weights" / "best.pt"

st.set_page_config(page_title="SafeSite AI · Safety Monitoring", page_icon="🦺", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --navy:#10233f; --blue:#2878c8; --cyan:#56b4e9; --ink:#17263c; --muted:#718096; --line:#e6edf4; --paper:#f5f8fc; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:linear-gradient(145deg,#f6f9fc 0%,#f1f5fa 55%,#f8fafc 100%); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#10233f 0%,#183b61 100%); border-right:0; }
[data-testid="stSidebar"] * { color:#e9f2fc; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius:10px; padding:8px 10px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#ffffff17; }
.brand-title { font:800 23px Manrope,sans-serif; letter-spacing:-.7px; color:#fff; }
.brand-sub { color:#a9c4df; font-size:11px; letter-spacing:1.4px; text-transform:uppercase; }
.eyebrow { color:#2878c8; font-size:11px; font-weight:700; letter-spacing:1.3px; text-transform:uppercase; margin-bottom:4px; }
.page-title { font:800 33px Manrope,sans-serif; color:#10233f; letter-spacing:-1.25px; margin:0; }
.page-caption { color:#738198; margin:5px 0 22px; font-size:14px; }
.section-title { font:700 18px Manrope,sans-serif; color:#10233f; margin:4px 0 12px; }
[data-testid="stMetric"] { background:#fff; border:1px solid #e7edf4; padding:17px 18px; border-radius:15px; box-shadow:0 8px 22px #183b6109; }
[data-testid="stMetricLabel"] { color:#718096; }
[data-testid="stMetricValue"] { color:#10233f; font:800 27px Manrope,sans-serif; }
.stButton>button, .stDownloadButton>button { border-radius:10px; font-weight:700; min-height:42px; }
.stButton>button[kind="primary"] { background:#2878c8; border:0; }
.block-container { max-width:1440px; padding-top:2rem; padding-bottom:3rem; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border:1px solid #e7edf4; border-radius:15px; }
.note { background:#eef5fb; border-left:4px solid #2878c8; border-radius:8px; padding:12px 15px; color:#49617b; font-size:13px; }
.status-good { color:#16804a; font-weight:700; } .status-bad { color:#c0394b; font-weight:700; }
.status-review { color:#b46a08; font-weight:700; }
</style>
""",
    unsafe_allow_html=True,
)

NAV = [
    "Dashboard", "Image Detection", "Video Detection", "Safety Analysis",
    "Statistics", "History", "Reports", "Model Information",
]
db = AnalysisDatabase(DB_PATH)


def safe_name(filename: str) -> str:
    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return name or "upload"


def page_header(title: str, caption: str, eyebrow: str = "SAFETY INTELLIGENCE") -> None:
    st.markdown(f'<div class="eyebrow">{eyebrow}</div><h1 class="page-title">{title}</h1><div class="page-caption">{caption}</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_engine(weights: str) -> PPEInferenceEngine:
    if not Path(weights).is_file():
        raise FileNotFoundError(f"Fichier de poids YOLO introuvable : {weights}")
    return PPEInferenceEngine(weights_path=Path(weights), conf_threshold=0.25, imgsz=IMG_SIZE, require_vest=None, device="cpu")


def configured_engine(weights: str, confidence: float, image_size: int, device: str) -> PPEInferenceEngine:
    """Réutilise un seul chargement par fichier et applique les paramètres demandés."""
    engine = load_engine(weights)
    engine.conf_threshold = confidence
    engine.imgsz = image_size
    engine.device = device
    return engine


def image_bytes_to_bgr(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Le fichier ne peut pas être décodé comme image. Essayez un JPG ou PNG valide.")
    return image


def save_analysis(
    *, filename: str, media_type: str, original_path: Path, annotated_path: Path,
    inference_ms: float, report: dict[str, Any], detections: list[dict[str, Any]],
) -> int:
    return db.add(
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        filename=filename, media_type=media_type, original_path=original_path,
        annotated_path=annotated_path, inference_ms=inference_ms,
        report=report, detections=detections,
    )


def display_report_metrics(report: dict[str, Any]) -> None:
    cols = st.columns(5)
    cols[0].metric("Personnes", report.get("total_persons", 0))
    cols[1].metric("Conformes", report.get("compliant_count", 0))
    cols[2].metric("Non conformes", report.get("non_compliant_count", 0))
    cols[3].metric("Casques", report.get("helmet_count", 0))
    cols[4].metric("Gilets", report.get("vest_count", 0))


def display_analysis_detail(analysis: dict[str, Any]) -> None:
    report = analysis["report"]
    display_report_metrics(report)
    if report.get("workers"):
        rows = []
        for w in report["workers"]:
            rows.append({
                "Personne": w.get("worker_id"),
                "Statut": w.get("status"),
                "Casque détecté": "Oui" if w.get("has_helmet") else "Non",
                "Gilet détecté": "Oui" if w.get("has_vest") else "Non",
                "Équipement(s) manquant(s)": ", ".join(w.get("missing_items", [])) or "—",
                "Confiance personne": w.get("confidence"),
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.markdown('<div class="note">Les alertes de conformité sont des aides à la décision. Vérifiez visuellement les associations personne/équipement avant toute conclusion de sécurité.</div>', unsafe_allow_html=True)


def engine_controls(key: str) -> tuple[str, float, int, str]:
    with st.expander("Paramètres du modèle", expanded=False):
        weights = st.text_input("Fichier de poids YOLO (.pt)", value=str(DEFAULT_MODEL), key=f"weights_{key}")
        c1, c2 = st.columns(2)
        conf = c1.slider("Seuil de confiance", 0.05, 0.90, 0.25, 0.05, key=f"conf_{key}")
        imgsz = c2.select_slider("Résolution d'inférence", options=[320, 416, 512, 640, 768], value=416, key=f"imgsz_{key}")
        gpu_available = bool(torch.cuda.is_available())
        options = ["CPU"] + (["GPU"] if gpu_available else [])
        selected_device = st.selectbox("Calcul", options, index=0, key=f"device_{key}")
    device = "0" if selected_device == "GPU" else "cpu"
    return weights.strip(), conf, int(imgsz), device


def get_analysis(analysis_id: int) -> dict[str, Any] | None:
    return db.get(int(analysis_id))


def show_dashboard() -> None:
    page_header("Safety Dashboard", "Vue d’ensemble des analyses réellement enregistrées.")
    records = db.list()
    totals = {
        "analyses": len(records),
        "persons": sum(int(a["report"].get("total_persons", 0)) for a in records),
        "compliant": sum(int(a["report"].get("compliant_count", 0)) for a in records),
        "violations": sum(int(a["report"].get("non_compliant_count", 0)) for a in records),
        "helmets": sum(int(a["report"].get("helmet_count", 0)) for a in records),
        "vests": sum(int(a["report"].get("vest_count", 0)) for a in records),
    }
    rate = 100 * totals["compliant"] / totals["persons"] if totals["persons"] else 0
    cards = st.columns(5)
    cards[0].metric("Analyses", totals["analyses"])
    cards[1].metric("Personnes", totals["persons"])
    cards[2].metric("Conformes", totals["compliant"])
    cards[3].metric("Alertes", totals["violations"])
    cards[4].metric("Conformité globale", f"{rate:.1f}%")
    if not records:
        st.info("Aucune analyse enregistrée pour l’instant. Ouvrez Image Detection ou Video Detection pour commencer.")
        return
    left, right = st.columns([1, 1.35])
    with left:
        st.markdown('<div class="section-title">Conformité observée</div>', unsafe_allow_html=True)
        pie = pd.DataFrame({"Statut": ["Conformes", "Non conformes"], "Personnes": [totals["compliant"], totals["violations"]]})
        if pie["Personnes"].sum():
            fig = px.pie(pie, names="Statut", values="Personnes", hole=.68, color="Statut", color_discrete_map={"Conformes": "#26a269", "Non conformes": "#d34a58"})
            fig.update_layout(margin=dict(t=10, b=5, l=5, r=5), legend_title=None, height=290)
            fig.update_traces(textinfo="percent+label", textfont_size=12)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Les analyses enregistrées ne contiennent pas encore de personne détectée.")
    with right:
        st.markdown('<div class="section-title">Activité récente</div>', unsafe_allow_html=True)
        df = pd.DataFrame([report_row(a) for a in reversed(records[-20:])])
        if not df.empty:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            fig = px.line(df, x="Date", y=["Conformes", "Non conformes"], markers=True, color_discrete_map={"Conformes": "#2878c8", "Non conformes": "#d34a58"})
            fig.update_layout(margin=dict(t=10, b=5, l=5, r=5), height=290, legend_title=None)
            st.plotly_chart(fig, width="stretch")
    st.markdown('<div class="section-title">Dernières analyses</div>', unsafe_allow_html=True)
    table = pd.DataFrame([report_row(a) for a in records[:8]])
    st.dataframe(table, width="stretch", hide_index=True)


def show_image_detection() -> None:
    page_header("Image Detection", "Importez une image pour lancer une détection YOLO réelle et consulter ses résultats.")
    weights, conf, imgsz, device = engine_controls("image")
    uploaded = st.file_uploader("Choisir une image de chantier", type=["jpg", "jpeg", "png"], key="image_upload")
    if uploaded:
        try:
            bgr = image_bytes_to_bgr(uploaded.getvalue())
            st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption=f"Image originale · {uploaded.name}", width="stretch")
            if st.button("Analyser l’image", type="primary", width="stretch"):
                with st.spinner("Chargement du modèle et analyse de l’image…"):
                    engine = configured_engine(weights, conf, imgsz, device)
                    result = engine.predict_image(bgr)
                    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
                    token = uuid.uuid4().hex[:10]
                    original = UPLOADS_DIR / f"{token}_{safe_name(uploaded.name)}"
                    annotated = OUTPUTS_DIR / "safesite" / f"{token}_{Path(safe_name(uploaded.name)).stem}_annotated.jpg"
                    annotated.parent.mkdir(parents=True, exist_ok=True)
                    original.write_bytes(uploaded.getvalue())
                    if not cv2.imwrite(str(annotated), result["annotated_image"]):
                        raise OSError("Impossible d'enregistrer l'image annotée.")
                    detections = [{"class": d.class_name, "confidence": round(float(d.confidence), 4), "bbox": [round(float(v), 2) for v in d.bbox]} for d in result["detections"]]
                    analysis_id = save_analysis(
                        filename=uploaded.name, media_type="image", original_path=original,
                        annotated_path=annotated, inference_ms=float(result["inference_ms"]),
                        report=result["report"].to_dict(), detections=detections,
                    )
                    st.session_state["active_analysis_id"] = analysis_id
                    st.success(f"Analyse #{analysis_id} terminée et enregistrée.")
        except Exception as exc:
            st.error(f"Analyse impossible : {exc}")
    active_id = st.session_state.get("active_analysis_id")
    analysis = get_analysis(active_id) if active_id else None
    if analysis and analysis["media_type"] == "image":
        st.markdown('<div class="section-title">Résultat de l’analyse</div>', unsafe_allow_html=True)
        display_report_metrics(analysis["report"])
        col1, col2 = st.columns(2)
        with col1:
            st.image(analysis["original_path"], caption="Originale", width="stretch")
        with col2:
            st.image(analysis["annotated_path"], caption="Détections YOLO et statut", width="stretch")
            st.download_button("Télécharger l’image annotée", data=Path(analysis["annotated_path"]).read_bytes(), file_name=Path(analysis["annotated_path"]).name, mime="image/jpeg")
        st.caption(f"{len(analysis['detections'])} objets détectés · {analysis['inference_ms']:.1f} ms · calcul {device.upper()}")
        dets = pd.DataFrame([{"Classe": d["class"], "Confiance": d["confidence"], "Boîte (x1,y1,x2,y2)": str(d["bbox"])} for d in analysis["detections"]])
        if not dets.empty:
            st.dataframe(dets, width="stretch", hide_index=True)


def process_video(
    source_path: Path, annotated_path: Path, engine: PPEInferenceEngine, stride: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], float, int]:
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise ValueError("La vidéo n'a pas pu être ouverte. Vérifiez le format et le codec.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("La vidéo ne contient pas de dimensions valides.")
    annotated_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(annotated_path), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps / stride), (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Impossible de créer la vidéo annotée MP4.")
    total_persons = compliant = violations = helmets = vests = sampled = 0
    total_ms = 0.0
    detections_summary: list[dict[str, Any]] = []
    last_report: dict[str, Any] = {}
    frame_i = 0
    progress = st.progress(0.0, text="Préparation de la vidéo…")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_i % stride == 0:
                result = engine.predict_image(frame, preprocess_letterbox=False)
                report = result["report"].to_dict()
                last_report = report
                sampled += 1
                total_persons += int(report.get("total_persons", 0))
                compliant += int(report.get("compliant_count", 0))
                violations += int(report.get("non_compliant_count", 0))
                helmets += int(report.get("helmet_count", 0))
                vests += int(report.get("vest_count", 0))
                total_ms += float(result["inference_ms"])
                detections_summary.extend({"frame": frame_i, "class": d.class_name, "confidence": round(float(d.confidence), 4), "bbox": [round(float(v), 2) for v in d.bbox]} for d in result["detections"])
                writer.write(result["annotated_image"])
            frame_i += 1
            if frame_count > 0 and frame_i % max(stride, 1) == 0:
                progress.progress(min(frame_i / frame_count, 1.0), text=f"Analyse vidéo · image {frame_i:,}/{frame_count:,}")
    finally:
        cap.release()
        writer.release()
        progress.empty()
    avg_ms = total_ms / sampled if sampled else 0.0
    rate = round(100 * compliant / total_persons, 2) if total_persons else 0.0
    aggregate = {
        "total_persons": total_persons, "compliant_count": compliant,
        "non_compliant_count": violations, "helmet_count": helmets,
        "vest_count": vests, "compliance_rate": rate,
        "workers": last_report.get("workers", []),
        "sampled_frames": sampled, "source_frames": frame_i, "frame_stride": stride,
    }
    return aggregate, detections_summary, avg_ms, sampled


def show_video_detection() -> None:
    page_header("Video Detection", "Échantillonnez une vidéo, détectez les EPI et téléchargez le clip annoté.")
    weights, conf, imgsz, device = engine_controls("video")
    stride = st.slider("Analyser une image toutes les N images", 1, 30, 5, help="Un pas plus élevé réduit le temps de traitement et la charge mémoire, au prix d'un échantillonnage moins dense.")
    uploaded = st.file_uploader("Choisir une vidéo", type=["mp4", "avi", "mov"], key="video_upload")
    if uploaded:
        st.video(uploaded.getvalue())
        st.caption(f"Fichier : {uploaded.name} · {uploaded.size / (1024*1024):.1f} Mo · calcul vidéo en flux, image par image.")
        if st.button("Analyser la vidéo", type="primary", width="stretch"):
            try:
                with st.spinner("Chargement du modèle…"):
                    engine = configured_engine(weights, conf, imgsz, device)
                token = uuid.uuid4().hex[:10]
                UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
                out_dir = OUTPUTS_DIR / "safesite"
                out_dir.mkdir(parents=True, exist_ok=True)
                suffix = Path(safe_name(uploaded.name)).suffix.lower() or ".mp4"
                original = UPLOADS_DIR / f"{token}_{safe_name(uploaded.name)}"
                annotated = out_dir / f"{token}_{Path(safe_name(uploaded.name)).stem}_annotated.mp4"
                original.write_bytes(uploaded.getvalue())
                with st.spinner("Analyse des images échantillonnées…"):
                    report, detections, avg_ms, sampled = process_video(original, annotated, engine, stride)
                analysis_id = save_analysis(
                    filename=uploaded.name, media_type="video", original_path=original,
                    annotated_path=annotated, inference_ms=avg_ms, report=report, detections=detections,
                )
                st.session_state["active_analysis_id"] = analysis_id
                st.success(f"Vidéo analysée : {sampled} images traitées. Résultat enregistré dans l’historique.")
            except Exception as exc:
                st.error(f"Analyse vidéo impossible : {exc}")
    active_id = st.session_state.get("active_analysis_id")
    analysis = get_analysis(active_id) if active_id else None
    if analysis and analysis["media_type"] == "video":
        st.markdown('<div class="section-title">Résultat vidéo</div>', unsafe_allow_html=True)
        display_report_metrics(analysis["report"])
        st.video(analysis["annotated_path"])
        st.download_button("Télécharger la vidéo annotée", data=Path(analysis["annotated_path"]).read_bytes(), file_name=Path(analysis["annotated_path"]).name, mime="video/mp4")
        st.caption(f"{analysis['report'].get('sampled_frames', 0)} images analysées · environ {analysis['inference_ms']:.1f} ms par image analysée · les compteurs sont cumulés sur les images échantillonnées.")


def show_safety_analysis() -> None:
    page_header("Safety Analysis", "Consultez les équipements associés à chaque personne et les écarts détectés.")
    records = db.list()
    if not records:
        st.info("Aucune analyse disponible. Analysez d’abord une image ou une vidéo.")
        return
    selected = st.selectbox("Analyse à consulter", records, format_func=lambda x: f"#{x['id']} · {x['filename']} · {x['created_at'][:16]}", key="safety_analysis_select")
    report = selected["report"]
    display_report_metrics(report)
    workers = report.get("workers", [])
    if not workers:
        st.info("Le modèle n’a associé aucune personne détectée dans ce résultat.")
    else:
        for worker in workers:
            status = worker.get("status", "À VÉRIFIER")
            cls = "status-good" if status == "CONFORME" else "status-bad"
            missing = ", ".join(worker.get("missing_items", [])) or "Aucun équipement manquant détecté"
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([1.1, 1, 1, 2.1])
                c1.markdown(f"**Personne #{worker.get('worker_id')}**")
                c2.markdown(f'<span class="{cls}">{status}</span>', unsafe_allow_html=True)
                c3.write(f"Casque : {'oui' if worker.get('has_helmet') else 'non'} · Gilet : {'oui' if worker.get('has_vest') else 'non'}")
                c4.write(f"À contrôler : {missing}")
    st.markdown('<div class="note">Une absence de détection n’est pas une preuve absolue d’absence d’équipement. Confirmez les alertes sur l’image avant toute décision opérationnelle.</div>', unsafe_allow_html=True)
    path = Path(selected["annotated_path"])
    if selected["media_type"] == "image" and path.is_file():
        st.image(str(path), caption="Image annotée", width="stretch")
    elif selected["media_type"] == "video" and path.is_file():
        st.video(str(path))


def show_statistics() -> None:
    page_header("Statistics", "Indicateurs calculés uniquement à partir des analyses sauvegardées.")
    records = db.list()
    if not records:
        st.info("Les graphiques apparaîtront après les premières analyses.")
        return
    total_people = sum(int(a["report"].get("total_persons", 0)) for a in records)
    compliant = sum(int(a["report"].get("compliant_count", 0)) for a in records)
    violations = sum(int(a["report"].get("non_compliant_count", 0)) for a in records)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Analyses", len(records))
    c2.metric("Personnes", total_people)
    c3.metric("Violations", violations)
    c4.metric("Conformité", f"{100*compliant/total_people:.1f}%" if total_people else "—")
    equipment = pd.DataFrame([
        {"Équipement": "Casques", "Détections": sum(int(a["report"].get("helmet_count", 0)) for a in records)},
        {"Équipement": "Gilets", "Détections": sum(int(a["report"].get("vest_count", 0)) for a in records)},
    ])
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="section-title">Équipements détectés</div>', unsafe_allow_html=True)
        st.plotly_chart(px.bar(equipment, x="Équipement", y="Détections", color="Équipement", color_discrete_sequence=["#2878c8", "#f0a244"]), width="stretch")
    with right:
        st.markdown('<div class="section-title">Conformité cumulée</div>', unsafe_allow_html=True)
        comp = pd.DataFrame({"Statut": ["Conformes", "Non conformes"], "Personnes": [compliant, violations]})
        if comp.Personnes.sum():
            st.plotly_chart(px.pie(comp, names="Statut", values="Personnes", hole=.55, color="Statut", color_discrete_map={"Conformes":"#26a269", "Non conformes":"#d34a58"}), width="stretch")
        else:
            st.info("Aucune personne enregistrée.")
    missing_counts: dict[str, int] = {}
    for a in records:
        for worker in a["report"].get("workers", []):
            for item in worker.get("missing_items", []):
                missing_counts[item] = missing_counts.get(item, 0) + 1
    if missing_counts:
        st.markdown('<div class="section-title">Équipements signalés comme manquants</div>', unsafe_allow_html=True)
        st.plotly_chart(px.bar(pd.DataFrame([{"Équipement manquant": k, "Signalements": v} for k, v in missing_counts.items()]), x="Équipement manquant", y="Signalements", color_discrete_sequence=["#d34a58"]), width="stretch")
    st.markdown('<div class="section-title">Détail des analyses</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([report_row(a) for a in records]), width="stretch", hide_index=True)


def show_history() -> None:
    page_header("History", "Retrouvez les anciennes analyses et leurs fichiers annotés.")
    records = db.list()
    if not records:
        st.info("L’historique est vide. Lancez une analyse pour créer la première entrée.")
        return
    search = st.text_input("Rechercher par nom de fichier", placeholder="Ex. chantier_01.jpg")
    filtered = [a for a in records if search.lower() in a["filename"].lower()]
    st.dataframe(pd.DataFrame([report_row(a) for a in filtered]), width="stretch", hide_index=True)
    if filtered:
        chosen = st.selectbox("Ouvrir une analyse", filtered, format_func=lambda x: f"#{x['id']} · {x['filename']} · {x['created_at'][:16]}", key="history_open")
        display_analysis_detail(chosen)
        result_path = Path(chosen["annotated_path"])
        if chosen["media_type"] == "image" and result_path.is_file():
            st.image(str(result_path), caption="Image annotée", width="stretch")
        elif chosen["media_type"] == "video" and result_path.is_file():
            st.video(str(result_path))


def show_reports() -> None:
    page_header("Reports", "Exportez un rapport PDF professionnel ou les données en CSV.")
    records = db.list()
    if not records:
        st.info("Aucune analyse à exporter.")
        return
    df = pd.DataFrame([report_row(a) for a in records])
    csv = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Télécharger toutes les analyses en CSV", data=csv, file_name="safesite_analyses.csv", mime="text/csv", type="primary")
    selected = st.selectbox("Analyse à exporter en PDF", records, format_func=lambda x: f"#{x['id']} · {x['filename']} · {x['created_at'][:16]}", key="report_select")
    if st.button("Générer le rapport PDF", type="primary"):
        try:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            pdf_path = REPORTS_DIR / f"rapport_safesite_{selected['id']}.pdf"
            create_pdf(selected, pdf_path)
            st.session_state["report_pdf_path"] = str(pdf_path)
            st.success("Rapport généré.")
        except Exception as exc:
            st.error(f"Génération PDF impossible : {exc}")
    pdf_path = st.session_state.get("report_pdf_path")
    if pdf_path and Path(pdf_path).is_file():
        st.download_button("Télécharger le PDF", data=Path(pdf_path).read_bytes(), file_name=Path(pdf_path).name, mime="application/pdf")


def show_model_info() -> None:
    page_header("Model Information", "État des poids actifs et performances réellement enregistrées.")
    weights, conf, imgsz, device = engine_controls("info")
    path = Path(weights)
    exists = path.is_file()
    engine = None
    load_error = None
    if exists:
        try:
            engine = configured_engine(str(path), conf, imgsz, device)
        except Exception as exc:
            load_error = str(exc)
    status = "Loaded" if engine is not None else ("Not loaded - file missing" if not exists else "Not loaded - error")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("État", status)
    c2.metric("Taille", f"{path.stat().st_size/1024/1024:.1f} Mo" if exists else "—")
    c3.metric("Résolution", f"{imgsz} × {imgsz}")
    c4.metric("Calcul demandé", "GPU" if device != "cpu" else "CPU")
    st.write(f"**Poids actifs :** `{path}`")
    if engine is not None:
        names = engine.model.names
        st.write("Architecture: YOLOv8 Nano object detection")
        st.write("Model classes: " + ", ".join(str(n) for n in names.values()))
        st.write("Confidence threshold: %.2f" % conf)
        st.write("Available accelerator: " + ("CUDA / GPU" if torch.cuda.is_available() else "CPU only"))
    elif load_error:
        st.error("The weights file exists, but the model could not load: " + load_error)
    metric_path = PROJECT_ROOT / "outputs" / "SafeVision_rapatrie" / "test_metrics.json"
    if metric_path.is_file():
        try:
            metrics = json.loads(metric_path.read_text(encoding="utf-8"))
            st.markdown('<div class="section-title">Métriques de test rapportées</div>', unsafe_allow_html=True)
            cols = st.columns(4)
            for col, key, label in zip(cols, ["precision", "recall", "mAP50", "mAP50_95"], ["Precision", "Recall", "mAP50", "mAP50-95"]):
                col.metric(label, f"{float(metrics[key]):.3f}" if key in metrics else "—")
            st.caption("Valeurs lues depuis outputs/SafeVision_rapatrie/test_metrics.json ; elles proviennent de l’évaluation sauvegardée, pas d’une mesure faite par cette page.")
        except (OSError, ValueError, KeyError) as exc:
            st.warning(f"Le fichier des métriques n’a pas pu être lu : {exc}")
    else:
        st.info("Aucun fichier de métriques d’évaluation trouvé dans le projet.")


with st.sidebar:
    st.markdown('''<div style="padding:8px 4px 20px"><svg width="48" height="48" viewBox="0 0 64 64" fill="none" aria-label="SafeSite AI shield and hard hat"><path d="M32 4 55 13v17c0 14-9 24-23 31C18 54 9 44 9 30V13L32 4Z" stroke="#7fc5ff" stroke-width="3"/><path d="M19 33a13 13 0 0 1 26 0v3H19v-3Z" fill="#f5a742"/><path d="M17 37h30v5H17zM32 20v13M22 29h20" stroke="#fff" stroke-width="3" stroke-linecap="round"/><circle cx="48" cy="18" r="3" fill="#65e0c0"/></svg><div class="brand-title">SafeSite AI</div><div class="brand-sub">Smart Construction Safety</div></div>''', unsafe_allow_html=True)
    st.markdown("<div style='color:#a9c4df;font-size:12px;margin:0 0 8px 10px'>WORKSPACE</div>", unsafe_allow_html=True)
    page = st.radio("Navigation", NAV, label_visibility="collapsed")
    st.markdown("<div style='height:1px;background:#ffffff25;margin:20px 0'></div>", unsafe_allow_html=True)
    st.caption("Surveillance intelligente de la sécurité des chantiers.")
    st.caption("Données et historique conservés localement dans ce projet.")

if page == "Dashboard":
    show_dashboard()
elif page == "Image Detection":
    show_image_detection()
elif page == "Video Detection":
    show_video_detection()
elif page == "Safety Analysis":
    show_safety_analysis()
elif page == "Statistics":
    show_statistics()
elif page == "History":
    show_history()
elif page == "Reports":
    show_reports()
elif page == "Model Information":
    show_model_info()


