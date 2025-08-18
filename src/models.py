import torch
import whisper
from whisper import available_models
from pyannote.audio import Pipeline
import gc
import logging
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
import os

logger = logging.getLogger(__name__)

WhisperSize = Literal[
    "tiny.en","tiny",
    "base.en","base",
    "small.en","small",
    "medium.en","medium",
    "large-v1","large-v2","large-v3","large",
    "large-v3-turbo","turbo"
]

class ModelManager:
    def __init__(self):
        self.whisper_models = {}
        self.diarization_pipeline = None
    
    def get_whisper_model(self, model_size: str = "large-v3"):
        if model_size not in available_models():
            logger.warning(f"Model '{model_size}' not available. Falling back to 'large'. Available: {available_models()}")
            model_size = "large"
        if model_size not in self.whisper_models:
            logger.info(f"Loading Whisper model '{model_size}'")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.whisper_models[model_size] = whisper.load_model(model_size, device=device)
        return self.whisper_models[model_size]
    
    def get_diarization_pipeline(self, use_auth_token):
        if self.diarization_pipeline is None:
            logger.info("Loading Pyannote diarization pipeline")
            token = use_auth_token or os.getenv("PYANNOTE_AUTH_TOKEN")
            if not token:
                raise ValueError("Pyannote auth token missing.")
            self.diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=token
            )
            try:
                if hasattr(self.diarization_pipeline, "segmentation") and hasattr(self.diarization_pipeline.segmentation, "threshold"):
                    self.diarization_pipeline.segmentation.threshold = 0.25
            except Exception:
                pass
        return self.diarization_pipeline
    
    def clear_cache(self):
        self.whisper_models = {}
        self.diarization_pipeline = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

class TranscribeParams(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), populate_by_name=True)
    whisper_size: WhisperSize = Field("large-v3", alias="model_size", description="Whisper model name")
    language: str = "Spanish (es)"
    vad_threshold: float = 0.8
    beam_size: int = 7
    beam_quantity: int = 7
    min_speakers: int = 2
    max_speakers: int = 3
    noise_reduce: bool = False
    gain_dB: float = 0.0
    compression: bool = True
    whisper_temp: float = 0.1
    automatic_gain_control: bool = True

model_manager = ModelManager()