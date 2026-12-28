import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import Settings
from app.schemas import (HealthResponse, ModelInfoResponse, PredictionResponse,
                         TransactionRequest)
from app.services.prediction import ModelArtifactsMissingError, PredictionService

log = logging.getLogger("fraud-api")
UNAVAILABLE = "Model is unavailable. Train the model first (python -m src.train)."


def create_app(artifacts_dir: Optional[Path] = None) -> FastAPI:
    settings = Settings()
    if artifacts_dir is not None:
        settings.artifacts_dir = Path(artifacts_dir)
    logging.basicConfig(level=settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.service = PredictionService.load(settings.artifacts_dir,
                                                       settings.explain_top_k)
            log.info("Model loaded")
        except ModelArtifactsMissingError as exc:
            app.state.service = None
            log.error("Model not loaded: %s", exc)
        yield

    app = FastAPI(title="Fraud Detection with Cost-Sensitive Decisioning", version="1.0.0",
                  lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        # Report field + message only; never echo input values (may be NaN/inf or sensitive).
        errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
                  for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    def service(request: Request) -> PredictionService:
        svc = request.app.state.service
        if svc is None:
            raise HTTPException(status_code=503, detail=UNAVAILABLE)
        return svc

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        loaded = request.app.state.service is not None
        return {"status": "ok" if loaded else "degraded", "model_loaded": loaded}

    @app.get("/model-info", response_model=ModelInfoResponse)
    def model_info(request: Request):
        return service(request).info()

    @app.post("/predict", response_model=PredictionResponse)
    def predict(transaction: TransactionRequest, request: Request, explain: bool = False):
        svc = service(request)
        try:
            return svc.predict(transaction.model_dump(), explain=explain)
        except Exception:
            log.exception("Prediction failed")
            raise HTTPException(status_code=500, detail="Prediction failed.")

    return app


app = create_app()
