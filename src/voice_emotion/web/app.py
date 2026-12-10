"""FastAPI backend serving the local Voice Emotion Lab web application."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from voice_emotion.config import ARTIFACTS_DIR, EMOTION_COLORS, EMOTION_LABELS
from voice_emotion.web.inference import EmotionInferenceEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(artifacts_dir: Path = ARTIFACTS_DIR) -> FastAPI:
    app = FastAPI(
        title="Voice Emotion Lab",
        description="Portuguese Speech Emotion Recognition with Pure CNNs (emoUERJ + EmoProsodyPort)",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    engine = EmotionInferenceEngine(artifacts_dir=artifacts_dir)
    app.state.engine = engine

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "models_ready": engine.is_ready,
            "loaded_models": list(engine.models.keys()),
            "device": str(engine.device),
        }

    @app.get("/api/models")
    def get_models() -> dict[str, object]:
        return {
            "ready": engine.is_ready,
            "dataset_mode": engine.results.get("dataset_mode"),
            "corpora": engine.results.get("corpora", {}),
            "total_clips": engine.results.get("total_clips", 0),
            "total_speakers": engine.results.get("total_speakers", 0),
            "n_folds": engine.results.get("n_folds", 0),
            "evaluation_protocol": engine.results.get("evaluation_protocol", ""),
            "class_names": engine.class_names,
            "emotion_labels": {k: EMOTION_LABELS.get(k, k.title()) for k in engine.class_names},
            "emotion_colors": {k: EMOTION_COLORS.get(k, "#38bdf8") for k in engine.class_names},
            "best_model": engine.results.get("best_model"),
            "models": engine.list_models_info(),
        }

    @app.get("/api/metrics")
    def get_metrics() -> JSONResponse:
        if not engine.results:
            raise HTTPException(status_code=404, detail="No evaluation metrics found. Run training first.")
        return JSONResponse(content=engine.results)

    @app.get("/api/plots/{filename}")
    def get_plot(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        plot_path = Path(artifacts_dir) / "plots" / safe_name
        if not plot_path.exists():
            raise HTTPException(status_code=404, detail=f"Plot '{safe_name}' not found.")
        return FileResponse(plot_path, media_type="image/png")

    @app.post("/api/predict")
    async def predict(
        audio: UploadFile = File(...),
        models: str | None = Form(default=None),
    ) -> JSONResponse:
        if not engine.is_ready:
            raise HTTPException(status_code=503, detail="Models are not loaded. Run scripts/train.py first.")
        data = await audio.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

        selected = [m.strip() for m in models.split(",") if m.strip()] if models else None
        try:
            result = engine.predict_audio_bytes(data, selected_models=selected)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to process audio: {exc}") from exc

        return JSONResponse(content=result)

    @app.get("/api/sample-predict")
    def sample_predict(
        emotion: str | None = Query(default=None),
        models: str | None = Query(default=None),
    ) -> JSONResponse:
        """Pick a real Brazilian Portuguese clip from the corpus and run live inference."""
        if not engine.is_ready:
            raise HTTPException(status_code=503, detail="Models are not loaded.")
        try:
            sample = engine.pick_random_sample(emotion=emotion)
            selected = [m.strip() for m in models.split(",") if m.strip()] if models else None
            audio_bytes = Path(sample["path"]).read_bytes()
            result = engine.predict_audio_bytes(audio_bytes, selected_models=selected)
            result["sample_info"] = {
                "filename": sample["filename"],
                "corpus": sample["corpus"],
                "speaker_id": sample["speaker_id"],
                "true_emotion": sample["emotion"],
                "true_label": sample["label"],
            }
            return JSONResponse(content=result)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_file)

    return app


app = create_app()
