"""Starlette REST API microservice for spam classification, explanation, and batch scanning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from src.agent import SpamExplanationAgent
from src.batch import scan_email_records
from src.email_parser import parse_raw_or_eml
from src.modern_signals import assess_modern_risk
from src.nlp_model import TFIDF_MODEL_PATH, load_tfidf_bundle, predict_email_nlp
from src.predict import load_model_bundle, predict_email
from src.schemas import AnalyzeRequest, BatchScanRequest, PredictRequest
from src.train import BEST_MODEL_PATH


async def _parse_json_body(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    try:
        payload = await request.json()
    except Exception:
        return None, JSONResponse({"detail": "Invalid JSON request body."}, status_code=400)
    if not isinstance(payload, dict):
        return None, JSONResponse({"detail": "JSON body must be an object."}, status_code=400)
    return payload, None


def create_app(
    model_path: str | Path = BEST_MODEL_PATH,
    nlp_model_path: str | Path = TFIDF_MODEL_PATH,
    agent_factory: Callable[[str | None], SpamExplanationAgent] | None = None,
) -> Starlette:
    """Create the ASGI REST API application."""
    resolved_model_path = Path(model_path)
    resolved_nlp_path = Path(nlp_model_path)

    def _get_agent(nim_model: str | None = None) -> SpamExplanationAgent:
        if agent_factory is not None:
            return agent_factory(nim_model)
        return SpamExplanationAgent(model=nim_model, model_path=resolved_model_path)

    async def health(request: Request) -> JSONResponse:
        if not resolved_model_path.exists():
            return JSONResponse(
                {"status": "degraded", "detail": "Model artifact not found."},
                status_code=503,
            )
        bundle = load_model_bundle(str(resolved_model_path))
        payload: dict[str, Any] = {
            "status": "ok",
            "model_name": bundle.get("model_name"),
            "test_metrics": bundle.get("test_metrics", {}),
        }
        if resolved_nlp_path.exists():
            nlp_bundle = load_tfidf_bundle(str(resolved_nlp_path))
            payload["nlp_model_name"] = nlp_bundle.get("model_name")
            payload["nlp_test_metrics"] = nlp_bundle.get("test_metrics", {})
        return JSONResponse(payload)

    async def predict_endpoint(request: Request) -> JSONResponse:
        payload, err = await _parse_json_body(request)
        if err is not None:
            return err
        try:
            req = PredictRequest.model_validate(payload)
        except ValidationError as exc:
            return JSONResponse({"detail": json.loads(exc.json())}, status_code=422)

        parsed_text, sec_signals = parse_raw_or_eml(req.text)
        prediction = predict_email(
            parsed_text,
            model_path=resolved_model_path,
            threshold=req.threshold,
        )
        nlp_pred = (
            predict_email_nlp(parsed_text, model_path=resolved_nlp_path, threshold=req.threshold)
            if resolved_nlp_path.exists()
            else None
        )
        modern_risk = assess_modern_risk(
            parsed_text,
            ml_spam_probability=prediction.spam_probability,
            threshold=req.threshold,
            security_signals=sec_signals,
        )
        return JSONResponse(
            {
                "prediction": prediction.model_dump(),
                "nlp_prediction": nlp_pred.model_dump() if nlp_pred is not None else None,
                "security_signals": sec_signals.model_dump(),
                "modern_risk": modern_risk.model_dump(),
            }
        )

    async def analyze_endpoint(request: Request) -> JSONResponse:
        payload, err = await _parse_json_body(request)
        if err is not None:
            return err
        try:
            req = AnalyzeRequest.model_validate(payload)
        except ValidationError as exc:
            return JSONResponse({"detail": json.loads(exc.json())}, status_code=422)

        parsed_text, sec_signals = parse_raw_or_eml(req.text)
        agent = _get_agent(req.nim_model)
        prediction, analysis = agent.analyze_email(
            parsed_text,
            threshold=req.threshold,
            security_signals=sec_signals,
        )
        nlp_pred = (
            predict_email_nlp(parsed_text, model_path=resolved_nlp_path, threshold=req.threshold)
            if resolved_nlp_path.exists()
            else None
        )
        modern_risk = assess_modern_risk(
            parsed_text,
            ml_spam_probability=prediction.spam_probability,
            threshold=req.threshold,
            security_signals=sec_signals,
        )
        return JSONResponse(
            {
                "prediction": prediction.model_dump(),
                "nlp_prediction": nlp_pred.model_dump() if nlp_pred is not None else None,
                "security_signals": sec_signals.model_dump(),
                "modern_risk": modern_risk.model_dump(),
                "analysis": analysis.model_dump(),
            }
        )

    async def batch_endpoint(request: Request) -> JSONResponse:
        payload, err = await _parse_json_body(request)
        if err is not None:
            return err
        try:
            req = BatchScanRequest.model_validate(payload)
        except ValidationError as exc:
            return JSONResponse({"detail": json.loads(exc.json())}, status_code=422)

        summary = scan_email_records(
            req.emails,
            threshold=req.threshold,
            model_path=resolved_model_path,
        )
        return JSONResponse(summary.model_dump())

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/predict", predict_endpoint, methods=["POST"]),
        Route("/analyze", analyze_endpoint, methods=["POST"]),
        Route("/batch", batch_endpoint, methods=["POST"]),
    ]
    return Starlette(routes=routes)


app = create_app()
