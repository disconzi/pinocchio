from datetime import time
from typing import Dict
import uuid
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import os
from .config import settings
from .diarization import router as diarization_router
from .models import model_manager
from .logging_setup import setup_logging

# Setup logging
setup_logging()

# In-memory progress store
progress_store: Dict[str, dict] = {}

app = FastAPI(title="SA Pinocchio Transcription API")

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(diarization_router)

# Serve static files
app.mount("/audio", StaticFiles(directory=settings.AUDIO_DIR), name="audio")
app.mount("/originals", StaticFiles(directory=settings.ORIGINALS_DIR), name="originals")
app.mount("/transcripts", StaticFiles(directory=settings.TRANSCRIPT_DIR), name="transcripts")

@app.get("/")
def health_check():
    logger.info("Health check hit")
    return {"status": "active", "optimized_for": "Chilean Spanish"}

@app.on_event("startup")
async def preload():
    import logging, time
    log = logging.getLogger("startup")
    t = time.time()
    try:
        model_manager.get_diarization_pipeline(settings.PYANNOTE_AUTH_TOKEN)
        model_manager.get_whisper_model("small")  # small quick preload
        log.info(f"Preload done in {time.time()-t:.2f}s")
    except Exception as e:
        log.warning(f"Preload skipped: {e}")

from fastapi import BackgroundTasks, UploadFile, Form
import uuid
import time
import os
from .diarization import diarization_transcribe  # Import your real function
from .config import settings

@app.post("/api/diarization/transcribe")
async def transcribe(audio: UploadFile, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    progress_store[job_id] = {"status": "started", "current": 0, "total": 0, "eta": None}
    background_tasks.add_task(run_transcription, audio, job_id)
    return {"job_id": job_id}

def analyze_audio_segments(audio):
    # Placeholder: Replace with actual audio segment analysis logic
    return 10  # Example: Assume 10 segments for now

def run_transcription(audio, job_id):
    # Analyze audio to get the real segment count
    total_segments = analyze_audio_segments(audio)
    if job_id not in progress_store:
        progress_store[job_id] = {}
    progress_store[job_id]["total"] = total_segments
    start = time.time()
    for i in range(total_segments):
        # ... process segment ...
        time.sleep(0.2)  # Simulate work
        progress_store[job_id]["current"] = i + 1
        elapsed = time.time() - start
        # Avoid division by zero
        if i + 1 > 0:
            remaining = (elapsed / (i + 1)) * (total_segments - (i + 1))
        else:
            remaining = 0
        progress_store[job_id]["eta"] = int(remaining)
    progress_store[job_id]["status"] = "done"

@app.get("/api/progress/{job_id}")
def get_progress(job_id: str):
    return progress_store.get(job_id, {"status": "unknown"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        log_config={
            "version": 1,
            "formatters": {
                "default": {
                    "format": "%(asctime)s - %(levelname)s - %(message)s"
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "default"
                }
            },
            "loggers": {
                "uvicorn": {"handlers": ["console"], "level": "INFO"},
                "src": {"handlers": ["console"], "level": "DEBUG"}
            }
        }
    )