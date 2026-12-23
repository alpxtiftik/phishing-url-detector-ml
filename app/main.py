"""Phishing URL Tespiti — FastAPI Web Uygulaması.

Çalıştırma:
    .venv/bin/uvicorn app.main:app --reload
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.features import (
    ALL_FEATURES,
    detect_domain_spoofing,
    explain_url_signals,
    extract_url_features,
    normalize_url,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

app = FastAPI(
    title="Phishing URL Detector API",
    description="Makine öğrenmesi tabanlı gerçek zamanlı oltalama (phishing) URL tespit servisi.",
    version="1.0.0",
)

# Statik dosyalar (arayüz ve eğitim grafikleri)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if MODELS_DIR.exists():
    app.mount("/models", StaticFiles(directory=MODELS_DIR), name="models")

_model: Any = None
_metrics: dict[str, Any] = {}


def load_artifacts() -> None:
    global _model, _metrics
    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
    if METRICS_PATH.exists():
        _metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))


load_artifacts()


class PredictRequest(BaseModel):
    url: str = Field(..., min_length=3, max_length=2048, description="Analiz edilecek URL")


class BatchPredictRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=50, description="Analiz edilecek URL listesi")


def predict_single(url: str) -> dict[str, Any]:
    if _model is None:
        load_artifacts()
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Eğitilmiş model bulunamadı. Önce 'python -m src.train' komutunu çalıştırın.",
        )

    cleaned = url.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="URL boş olamaz.")

    feats = extract_url_features(cleaned)
    spoofing = detect_domain_spoofing(cleaned)
    df = pd.DataFrame([feats], columns=ALL_FEATURES)
    ml_proba_phishing = float(_model.predict_proba(df)[0, 1])

    # Hibrit güvenlik katmanı: IDN Homograph veya Marka Taklidi (Typosquatting)
    # tespit edildiğinde risk skoru yüksek güvenlik eşiğine yükseltilir.
    proba_phishing = ml_proba_phishing
    if spoofing["has_non_ascii"] and spoofing["is_brand_spoof"]:
        proba_phishing = max(proba_phishing, 0.96)
    elif spoofing["has_non_ascii"] or spoofing["is_brand_spoof"]:
        proba_phishing = max(proba_phishing, 0.88)

    proba_safe = 1.0 - proba_phishing
    is_phishing = proba_phishing >= 0.5

    if proba_phishing >= 0.70:
        risk_level = "Yüksek"
    elif proba_phishing >= 0.40:
        risk_level = "Orta"
    else:
        risk_level = "Düşük"

    return {
        "url": cleaned,
        "normalized_url": normalize_url(cleaned),
        "prediction": "phishing" if is_phishing else "safe",
        "label_tr": "Phishing (Zararlı)" if is_phishing else "Güvenli",
        "phishing_probability": round(proba_phishing * 100, 2),
        "ml_probability": round(ml_proba_phishing * 100, 2),
        "safe_probability": round(proba_safe * 100, 2),
        "risk_level": risk_level,
        "model_name": _metrics.get("best_model", "ML Model"),
        "features": feats,
        "signals": explain_url_signals(cleaned, feats, spoofing=spoofing, is_phishing=is_phishing),
    }


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    if _model is None:
        load_artifacts()
    return {
        "status": "ok" if _model is not None else "model_missing",
        "best_model": _metrics.get("best_model"),
    }


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    if not _metrics:
        load_artifacts()
    if not _metrics:
        raise HTTPException(status_code=404, detail="Model metrik dosyası henüz oluşturulmadı.")
    return _metrics


@app.post("/api/predict")
def predict_url(payload: PredictRequest) -> dict[str, Any]:
    return predict_single(payload.url)


@app.post("/api/predict/batch")
def predict_batch(payload: BatchPredictRequest) -> dict[str, Any]:
    items = [u.strip() for u in payload.urls if u.strip()]
    if not items:
        raise HTTPException(status_code=400, detail="Geçerli bir URL girilmedi.")
    results = [predict_single(u) for u in items]
    phishing_count = sum(1 for r in results if r["prediction"] == "phishing")
    return {
        "total": len(results),
        "phishing_count": phishing_count,
        "safe_count": len(results) - phishing_count,
        "results": results,
    }
