"""Launch the local Voice Emotion Lab PT-BR web server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Voice Emotion Lab PT-BR locally.")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000).")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development.")
    args = parser.parse_args()

    print(f"Starting Voice Emotion Lab PT-BR at http://{args.host}:{args.port}")
    uvicorn.run("voice_emotion.web.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
