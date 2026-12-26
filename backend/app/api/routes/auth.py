from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.dependencies import admin_user, current_user
from app.core.security import create_access_token, hash_password, verify_password
from app.database.session import get_db
from app.models.analysis import User
from app.schemas.auth import BootstrapRequest, Credentials, TokenResponse, UserCreate, UserOut

router = APIRouter(prefix="/auth", tags=["authentification"])


def _login_response(user: User) -> TokenResponse:
    return TokenResponse(access_token=create_access_token(user.id), user=UserOut.model_validate(user))


@router.get("/setup-status")
def setup_status(db: Session = Depends(get_db)) -> dict[str, bool]:
    return {"admin_exists": db.scalar(select(func.count()).select_from(User).where(User.role == "admin", User.active.is_(True))) > 0}


@router.post("/bootstrap", response_model=TokenResponse, status_code=201)
def bootstrap_admin(payload: BootstrapRequest, db: Session = Depends(get_db)) -> TokenResponse:
    if db.scalar(select(func.count()).select_from(User).where(User.role == "admin", User.active.is_(True))):
        raise HTTPException(409, "Le compte administrateur initial est déjà créé.")
    user = User(email=payload.email.strip().lower(), display_name=payload.display_name.strip(), password_hash=hash_password(payload.password), role="admin")
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "Cette adresse e-mail est déjà utilisée.") from exc
    db.refresh(user)
    return _login_response(user)


@router.post("/login", response_model=TokenResponse)
def login(payload: Credentials, db: Session = Depends(get_db)) -> TokenResponse:
    user = db.scalar(select(User).where(User.email == payload.email.strip().lower()))
    if user is None or not user.active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Adresse e-mail ou mot de passe invalide.")
    return _login_response(user)


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)) -> User:
    return user


@router.get("/users", response_model=list[UserOut])
def list_users(_: User = Depends(admin_user), db: Session = Depends(get_db)) -> list[User]:
    return list(db.scalars(select(User).order_by(User.created_at.desc())).all())


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(payload: UserCreate, _: User = Depends(admin_user), db: Session = Depends(get_db)) -> User:
    if payload.role not in {"admin", "operator"}:
        raise HTTPException(422, "Le rôle doit être admin ou operator.")
    user = User(email=payload.email.strip().lower(), display_name=payload.display_name.strip(), password_hash=hash_password(payload.password), role=payload.role)
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "Cette adresse e-mail est déjà utilisée.") from exc
    db.refresh(user)
    return user


@router.patch("/users/{user_id}/active", response_model=UserOut)
def set_user_active(user_id: int, active: bool, actor: User = Depends(admin_user), db: Session = Depends(get_db)) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(404, "Utilisateur introuvable.")
    if user.id == actor.id and not active:
        raise HTTPException(409, "Vous ne pouvez pas désactiver votre propre compte.")
    if user.role == "admin" and not active:
        other_admins = db.scalar(select(func.count()).select_from(User).where(User.role == "admin", User.active.is_(True), User.id != user.id))
        if not other_admins:
            raise HTTPException(409, "Conservez au moins un compte administrateur actif.")
    user.active = active
    db.commit()
    db.refresh(user)
    return user

