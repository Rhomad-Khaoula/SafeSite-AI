import base64
from datetime import datetime, timezone

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.ai.model_registry import model_registry
from app.api.dependencies import current_user
from app.core.config import MAX_IMAGE_BYTES
from app.database.session import get_db
from app.models.analysis import Alert, Analysis, Site, User
from app.schemas.camera import CameraSessionCreate, CameraSessionOut
from app.services.camera_service import LiveSession, camera_sessions
from app.services.safety_analysis import associate_equipment
from app.tracking.bytetrack import ByteTrackSession

router = APIRouter(prefix="/camera", tags=["webcam locale"])


@router.post("/sessions", response_model=CameraSessionOut, status_code=201)
def start_session(payload: CameraSessionCreate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> CameraSessionOut:
    site = db.get(Site, payload.site_id)
    if site is None or not site.active:
        raise HTTPException(404, "Site actif introuvable.")
    try:
        tracker_model = model_registry.create_tracker_model()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    row = Analysis(site_id=site.id, user_id=user.id, source_name="Webcam locale", media_type="camera", status="running", counts_by_class={"Person": 0, "Hardhat": 0, "Safety Vest": 0}, result={"frame_count": 0, "tracked_people": {}, "alerts_created": 0})
    db.add(row)
    db.commit()
    db.refresh(row)
    tracker = ByteTrackSession(tracker_model, confidence=payload.confidence, image_size=payload.image_size)
    camera_sessions.add(LiveSession(analysis_id=row.id, user_id=user.id, tracker=tracker))
    return CameraSessionOut(session_id=row.id, status=row.status, unique_persons=0)


@router.post("/sessions/{session_id}/frame")
def process_frame(session_id: int, file: UploadFile = File(...), user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    live = camera_sessions.get(session_id)
    row = db.get(Analysis, session_id)
    if live is None or row is None or row.user_id != user.id or row.status != "running":
        raise HTTPException(404, "Session webcam inactive ou introuvable.")
    if file.content_type not in {"image/jpeg", "image/png", "application/octet-stream"}:
        raise HTTPException(415, "La webcam doit transmettre une frame JPEG ou PNG.")
    content = file.file.read(MAX_IMAGE_BYTES + 1)
    file.file.close()
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Frame trop volumineuse.")
    frame = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(422, "Frame image invalide.")
    with live.lock:
        try:
            output, track_ids = live.tracker.track_frame(frame, model_registry.device)
        except Exception as exc:
            raise HTTPException(500, f"Échec de l’inférence webcam : {exc}") from exc
        detections = output["detections"]
        assessments = associate_equipment(detections)
        people = [item for item in detections if item["class_name"] == "Person"]
        for assessment, person in zip(assessments, people):
            assessment["track_id"] = person.get("track_id")
        live.unique_track_ids.update(track_ids)
        aggregate = dict(row.counts_by_class or {})
        frame_counts = output["counts_by_class"]
        for class_name in ("Person", "Hardhat", "Safety Vest"):
            aggregate[class_name] = int(aggregate.get(class_name, 0)) + int(frame_counts.get(class_name, 0))
        state = dict(row.result or {})
        tracked = dict(state.get("tracked_people", {}))
        for assessment in assessments:
            track_id = assessment.get("track_id")
            if track_id is None:
                continue
            tracked[str(track_id)] = {**assessment, "last_seen": datetime.now(timezone.utc).isoformat()}
            if assessment["status"] == "a_verifier" and track_id not in live.alert_track_ids:
                live.alert_track_ids.add(track_id)
                db.add(Alert(site_id=row.site_id, analysis_id=row.id, track_id=track_id, reason=assessment["reason"], status="pending"))
        state["tracked_people"] = tracked
        state["frame_count"] = int(state.get("frame_count", 0)) + 1
        state["last_frame_detections"] = [{k: v for k, v in item.items()} for item in detections]
        state["alerts_created"] = len(live.alert_track_ids)
        row.result = state
        row.counts_by_class = aggregate
        row.total_detections = int(row.total_detections) + len(detections)
        row.unique_persons = len(live.unique_track_ids)
        db.commit()
        output["assessments"] = assessments
        output["session_id"] = session_id
        output["unique_persons"] = len(live.unique_track_ids)
        output["unique_track_ids"] = sorted(live.unique_track_ids)
        output["alerts_created"] = len(live.alert_track_ids)
        return output


@router.post("/sessions/{session_id}/stop", response_model=CameraSessionOut)
def stop_session(session_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> CameraSessionOut:
    row = db.get(Analysis, session_id)
    live = camera_sessions.get(session_id)
    if row is None or row.user_id != user.id:
        raise HTTPException(404, "Session webcam introuvable.")
    if live is None:
        return CameraSessionOut(session_id=row.id, status=row.status, unique_persons=row.unique_persons)
    with live.lock:
        state = dict(row.result or {})
        state["unique_track_ids"] = sorted(live.unique_track_ids)
        state["alerts_created"] = len(live.alert_track_ids)
        row.result = state
        row.status = "completed"
        row.ended_at = datetime.now(timezone.utc)
        db.commit()
        camera_sessions.pop(session_id)
    return CameraSessionOut(session_id=row.id, status=row.status, unique_persons=row.unique_persons)
