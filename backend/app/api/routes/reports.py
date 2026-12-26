import csv
import io
from datetime import date

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.dependencies import current_user
from app.database.session import get_db
from app.models.analysis import Alert, Analysis, Site, User

router = APIRouter(prefix="/reports", tags=["rapports"])


def _rows(db: Session, site_id: int | None) -> list[tuple[Analysis, str, int, int]]:
    alert_count = select(func.count(Alert.id)).where(Alert.analysis_id == Analysis.id).correlate(Analysis).scalar_subquery()
    pending_count = select(func.count(Alert.id)).where(Alert.analysis_id == Analysis.id, Alert.status == "pending").correlate(Analysis).scalar_subquery()
    statement = select(Analysis, Site.name, alert_count, pending_count).join(Site, Site.id == Analysis.site_id).order_by(Analysis.created_at.desc())
    if site_id is not None:
        statement = statement.where(Analysis.site_id == site_id)
    return list(db.execute(statement).all())


@router.get("/analyses.csv")
def csv_report(site_id: int | None = None, _: User = Depends(current_user), db: Session = Depends(get_db)) -> StreamingResponse:
    stream = io.StringIO(newline="")
    stream.write("\ufeff")
    writer = csv.writer(stream)
    writer.writerow(["Analyse", "Date", "Site", "Type", "État", "Détections", "Personnes observées", "Person", "Hardhat", "Safety Vest", "Alertes", "Alertes ouvertes"])
    for item, site_name, alert_total, pending in _rows(db, site_id):
        writer.writerow([item.id, item.created_at.isoformat() if item.created_at else "", site_name, item.media_type, item.status, item.total_detections, item.unique_persons, *(item.counts_by_class.get(name, 0) for name in ("Person", "Hardhat", "Safety Vest")), alert_total, pending])
    data = stream.getvalue().encode("utf-8")
    return StreamingResponse(iter([data]), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": f"attachment; filename=safesite-analyses-{date.today().isoformat()}.csv"})


@router.get("/analyses.pdf")
def pdf_report(site_id: int | None = None, _: User = Depends(current_user), db: Session = Depends(get_db)) -> StreamingResponse:
    rows = _rows(db, site_id)
    output = io.BytesIO()
    doc = SimpleDocTemplate(output, pagesize=landscape(A4), title="SafeSite AI — Rapport")
    styles = getSampleStyleSheet()
    story = [Paragraph("SafeSite AI — Rapport d’analyses", styles["Title"]), Paragraph(f"Généré le {date.today().isoformat()} · {len(rows)} analyses réelles", styles["Normal"]), Spacer(1, 16)]
    table_data = [["ID", "Date", "Site", "Type", "État", "Détections", "Personnes", "Person", "Hardhat", "Vest", "Alertes", "Ouvertes"]]
    for item, site_name, alert_total, pending in rows:
        table_data.append([str(item.id), item.created_at.strftime("%Y-%m-%d %H:%M") if item.created_at else "", site_name[:30], item.media_type, item.status, str(item.total_detections), str(item.unique_persons), *(str(item.counts_by_class.get(name, 0)) for name in ("Person", "Hardhat", "Safety Vest")), str(alert_total), str(pending)])
    table = Table(table_data, repeatRows=1, colWidths=[32, 88, 130, 45, 56, 52, 48, 40, 45, 38, 42, 45])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#18334f")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#ccd6e0")), ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f9")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(table)
    doc.build(story)
    output.seek(0)
    return StreamingResponse(output, media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename=safesite-analyses-{date.today().isoformat()}.pdf"})
