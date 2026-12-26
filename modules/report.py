"""Génération de rapports SafeSite AI en PDF et en lignes CSV."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


NAVY = colors.HexColor("#10233F")
BLUE = colors.HexColor("#2878C8")
PALE = colors.HexColor("#EEF4FA")
RED = colors.HexColor("#C83D4D")
GREEN = colors.HexColor("#198754")


def report_row(analysis: dict[str, Any]) -> dict[str, Any]:
    report = analysis["report"]
    return {
        "ID": analysis["id"],
        "Date": analysis["created_at"],
        "Fichier": analysis["filename"],
        "Type": analysis["media_type"],
        "Personnes": report.get("total_persons", 0),
        "Conformes": report.get("compliant_count", 0),
        "Non conformes": report.get("non_compliant_count", 0),
        "Casques": report.get("helmet_count", 0),
        "Gilets": report.get("vest_count", 0),
        "Conformité (%)": report.get("compliance_rate", 0),
        "Inférence (ms)": analysis.get("inference_ms", 0),
    }


def create_pdf(analysis: dict[str, Any], destination: Path) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(destination), pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Brand", parent=styles["Title"], textColor=NAVY, fontSize=22, leading=27))
    styles.add(ParagraphStyle(name="SubBrand", parent=styles["Normal"], textColor=BLUE, fontSize=10))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], textColor=NAVY, spaceBefore=12, spaceAfter=7))
    styles.add(ParagraphStyle(name="SmallSafe", parent=styles["BodyText"], fontSize=8.5, leading=12, alignment=TA_LEFT))

    r = analysis["report"]
    story = [
        Paragraph("◈ SafeSite AI", styles["Brand"]),
        Paragraph("Surveillance intelligente de la sécurité des chantiers", styles["SubBrand"]),
        Spacer(1, 7 * mm),
        Paragraph("Rapport d'analyse de sécurité", styles["Heading1"]),
        Paragraph(f"Analyse #{analysis['id']} · {escape(analysis['created_at'])}", styles["BodyText"]),
        Paragraph(f"Fichier : {escape(analysis['filename'])} · Type : {escape(analysis['media_type'])}", styles["BodyText"]),
        Spacer(1, 5 * mm),
    ]
    kpis = [
        ["Personnes", "Conformes", "Non conformes", "Conformité"],
        [str(r.get("total_persons", 0)), str(r.get("compliant_count", 0)), str(r.get("non_compliant_count", 0)), f"{r.get('compliance_rate', 0)}%"],
    ]
    table = Table(kpis, colWidths=[42 * mm] * 4)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, 1), PALE), ("TEXTCOLOR", (0, 1), (-1, 1), NAVY),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BOX", (0, 0), (-1, -1), .5, colors.HexColor("#D7E1EC")), ("INNERGRID", (0, 0), (-1, -1), .35, colors.white),
        ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.extend([table, Paragraph("Équipements détectés", styles["Section"]),
                  Paragraph(f"Casques : {r.get('helmet_count', 0)} · Gilets : {r.get('vest_count', 0)} · Inférence : {analysis.get('inference_ms', 0):.1f} ms", styles["BodyText"])])

    workers = r.get("workers", [])
    if workers:
        story.append(Paragraph("Contrôle par personne", styles["Section"]))
        rows = [["Personne", "Statut", "Casque", "Gilet", "Éléments manquants"]]
        for worker in workers:
            rows.append([
                str(worker.get("worker_id", "—")), worker.get("status", "À vérifier"),
                "Oui" if worker.get("has_helmet") else "Non", "Oui" if worker.get("has_vest") else "Non",
                ", ".join(worker.get("missing_items", [])) or "—",
            ])
        wt = Table(rows, colWidths=[20 * mm, 35 * mm, 23 * mm, 23 * mm, 60 * mm], repeatRows=1)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#D7E1EC")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]
        for i, worker in enumerate(workers, start=1):
            style.append(("TEXTCOLOR", (1, i), (1, i), GREEN if worker.get("status") == "CONFORME" else RED))
        wt.setStyle(TableStyle(style))
        story.append(wt)

    original = Path(analysis["original_path"])
    annotated = Path(analysis["annotated_path"])
    if analysis["media_type"] == "image" and original.is_file() and annotated.is_file():
        story.append(PageBreak())
        story.append(Paragraph("Images de l'analyse", styles["Section"]))
        for label, path in [("Image originale", original), ("Image annotée", annotated)]:
            story.append(Paragraph(label, styles["SubBrand"]))
            im = Image(str(path))
            ratio = min(175 * mm / im.imageWidth, 105 * mm / im.imageHeight)
            im.drawWidth = im.imageWidth * ratio
            im.drawHeight = im.imageHeight * ratio
            story.extend([im, Spacer(1, 5 * mm)])
    elif analysis["media_type"] == "video":
        story.append(Spacer(1, 5 * mm))
        story.append(Paragraph(f"Vidéo annotée sauvegardée dans : {escape(str(annotated))}", styles["SmallSafe"]))

    conclusion = "Aucune personne détectée." if not r.get("total_persons") else (
        f"{r.get('non_compliant_count', 0)} personne(s) signalée(s) comme non conforme(s). "
        "Une vérification humaine reste recommandée pour les associations incertaines."
    )
    story.extend([Paragraph("Conclusion", styles["Section"]), Paragraph(escape(conclusion), styles["BodyText"])])
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return destination


def _footer(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D7E1EC"))
    canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(18 * mm, 9 * mm, "SafeSite AI · Rapport généré à partir des résultats réels du modèle")
    canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()
