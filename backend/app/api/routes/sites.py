from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.dependencies import admin_user, current_user
from app.database.session import get_db
from app.models.analysis import Analysis, Site, User
from app.schemas.sites import SiteCreate, SiteOut, SiteUpdate

router = APIRouter(prefix="/sites", tags=["sites"])


@router.get("", response_model=list[SiteOut])
def list_sites(include_inactive: bool = False, _: User = Depends(current_user), db: Session = Depends(get_db)) -> list[Site]:
    statement = select(Site).order_by(Site.name)
    if not include_inactive:
        statement = statement.where(Site.active.is_(True))
    return list(db.scalars(statement).all())


@router.post("", response_model=SiteOut, status_code=201)
def create_site(payload: SiteCreate, _: User = Depends(admin_user), db: Session = Depends(get_db)) -> Site:
    site = Site(name=payload.name.strip(), address=payload.address, description=payload.description)
    db.add(site)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "Un site porte déjà ce nom.") from exc
    db.refresh(site)
    return site


@router.patch("/{site_id}", response_model=SiteOut)
def update_site(site_id: int, payload: SiteUpdate, _: User = Depends(admin_user), db: Session = Depends(get_db)) -> Site:
    site = db.get(Site, site_id)
    if site is None:
        raise HTTPException(404, "Site introuvable.")
    for key, value in payload.model_dump(exclude_unset=True).items():
        setattr(site, key, value.strip() if isinstance(value, str) else value)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "Un site porte déjà ce nom.") from exc
    db.refresh(site)
    return site


@router.delete("/{site_id}", status_code=204)
def delete_site(site_id: int, _: User = Depends(admin_user), db: Session = Depends(get_db)) -> None:
    site = db.get(Site, site_id)
    if site is None:
        raise HTTPException(404, "Site introuvable.")
    if db.scalar(select(Analysis.id).where(Analysis.site_id == site_id).limit(1)) is not None:
        raise HTTPException(409, "Ce site possède un historique ; désactivez-le pour conserver les analyses.")
    db.delete(site)
    db.commit()

