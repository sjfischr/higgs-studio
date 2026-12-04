"""
Higgs Studio — Local Speech Studio for Higgs Audio v3 TTS.

Runs a FastAPI + Uvicorn server on http://127.0.0.1:8000 with a clean
editorial web interface (Vozes, Gerar, Lotes multi-personagem, Histórico, Configuração).
"""

import logging
import os
import sys
import threading
import webbrowser

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api import create_api_router
from system_check import check_cuda_status

load_dotenv()


class Config:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.getenv("MODEL_DIR", os.path.join(BASE_DIR, "models"))
    OUTPUT_DIR = os.getenv("OUTPUT_DIR", os.path.join(BASE_DIR, "outputs"))
    LOG_DIR = os.getenv("LOG_DIR", os.path.join(BASE_DIR, "logs"))
    LOG_FILE = os.path.join(LOG_DIR, "higgs_studio.log")
    FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

    HIGGS_SUBDIR = "higgs-audio-v3-tts-4b"
    MOONSHINE_SUBDIR = "moonshine-base"

    @classmethod
    def ensure_directories(cls):
        for p in [cls.MODEL_DIR, cls.OUTPUT_DIR, cls.LOG_DIR, cls.FRONTEND_DIR]:
            os.makedirs(p, exist_ok=True)

    @classmethod
    def higgs_path(cls):
        return os.path.join(cls.MODEL_DIR, cls.HIGGS_SUBDIR)

    @classmethod
    def moonshine_path(cls):
        return os.path.join(cls.MODEL_DIR, cls.MOONSHINE_SUBDIR)


def setup_logging():
    Config.ensure_directories()
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if root.hasHandlers():
        root.handlers.clear()
    fh = logging.FileHandler(Config.LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    root.addHandler(ch)


setup_logging()
logger = logging.getLogger("higgs_studio")

app = FastAPI(title="Higgs Studio", version="2.0.0")
app.include_router(create_api_router(Config))
app.mount("/static", StaticFiles(directory=Config.FRONTEND_DIR), name="static")


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(Config.FRONTEND_DIR, "index.html"))


def _open_browser_soon(url: str):
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()


if __name__ == "__main__":
    cuda = check_cuda_status()
    logger.info(f"CUDA: {cuda.summary}")
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "127.0.0.1")
    url = f"http://{host}:{port}"
    logger.info(f"Starting Higgs Studio at {url}")
    if os.getenv("NO_BROWSER", "0") != "1":
        _open_browser_soon(url)
    uvicorn.run(app, host=host, port=port, log_level="info")
