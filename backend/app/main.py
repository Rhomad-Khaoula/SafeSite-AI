from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import alerts, auth, camera, dashboard, detection, health, model, records, reports, sites
from app.core.config import CORS_ORIGINS

app = FastAPI(
    title="SafeSite AI API",
    description="SafeSite AI REST API: local webcam, image inference, history, sites, alerts and reports.",
    version="0.2.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
)
for router in (health.router, auth.router, model.router, detection.router, camera.router, sites.router, records.router, alerts.router, dashboard.router, reports.router):
    app.include_router(router, prefix="/api")
