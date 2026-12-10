"""FastAPI web application and inference engine."""

from voice_emotion.web.app import app, create_app
from voice_emotion.web.inference import EmotionInferenceEngine

__all__ = ["EmotionInferenceEngine", "app", "create_app"]
