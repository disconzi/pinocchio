from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from pydub import AudioSegment
import tempfile
import os
import json
import time
import logging
import re  # Added for post_process_chilean_spanish
from collections import OrderedDict
from .models import model_manager
from .preprocessing import apply_audio_treatments
from .config import settings
from whisper import available_models

router = APIRouter()
logger = logging.getLogger(__name__)

LANGUAGE_MAP = {
    "es-CL": "es",
    "es": "es",
    "en-US": "en",
    "en": "en",
    "pt": "pt",
    "pt-BR": "pt",
}

def post_process_chilean_spanish(text: str) -> str:
    """Enhanced Chilean Spanish corrections"""
    replacements = {
        r'\bpal otro\b': "pa'l otro",
        r'\bpo\b': "po'",
        r'\bchiquillos\b': "cabros",
        r'\bweon\b': "weón",
        r'\bsi po\b': "sí poh",
        r'\bvo(s)?\b': "vo'",
        r'\bnaiden\b': "naidie",
    }
    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text

@router.get("/api/diarization/parameters")
def list_parameter_definitions():
    """Structured metadata for front-end form generation."""
    return {
        "general": {
            "language": "Input language locale (maps to Whisper language code). Ex: es-CL, en, pt-BR.",
            "model_size": "Whisper model variant. Larger = better quality, slower & more RAM.",
            "min_speakers": "Lower bound for expected speakers (diarization constraint).",
            "max_speakers": "Upper bound for expected speakers (diarization constraint).",
            "vad_threshold": "Voice activity probability threshold (lower = more segments, higher = stricter)."
        },
        "preprocessing": {
            "noise_reduce": "Apply spectral noise reduction (slow for long audio).",
            "reduction_db": "Approximate aggressiveness (0–40). Higher may introduce artifacts.",
            "voice_enhance": "Apply band-pass filtering + dynamic range compression.",
            "apply_gain": "Loudness normalization toward target_lufs.",
            "target_lufs": "Target loudness (LUFS). Typical podcast: -16 (stereo) / -19 (mono).",
            "remove_silence": "Remove detected silence segments before diarization.",
            "silence_thresh": "Silence threshold dBFS (e.g. -45). Higher (less negative) removes more.",
            "min_silence_len": "Minimum silence length (ms) to qualify for removal."
        },
        "whisper_decoding": {
            "beam_size": "Beam search width (larger = better accuracy, slower).",
            "best_of": "Number of sampled candidates when not using temperature=0; with temperature=0 acts similar to beam search.",
            "whisper_temp": "Starting sampling temperature. 0 = deterministic.",
            "temperature_increment_on_fallback": "Temperature added on each fallback attempt when decoding fails thresholds.",
            "compression_ratio_threshold": "Abort & retry if gzip compression ratio of output exceeds this (indicates hallucination).",
            "logprob_threshold": "Abort & retry if avg log-prob below this (set very low to effectively disable).",
            "no_speech_threshold": "If no-speech probability exceeds this and text is short -> treat as silence.",
            "condition_on_previous_text": "Feed previous segment text as context (improves coherence; can bias).",
            "initial_prompt": "Optional priming text or domain vocabulary.",
            "length_penalty": "Adjust preference for longer ( >1 ) or shorter ( <1 ) outputs in beam search.",
            "patience": "Beam search termination patience (e.g. 1.0 = default).",
            "suppress_blank": "Suppress blank tokens.",
            "suppress_tokens": "Comma list of token IDs to suppress (-1 = library default).",
            "word_timestamps": "Enable per-word timestamps (slower)."
        },
        "control": {
            "keep_cache": "Keep models in memory after request for reuse (faster subsequent calls)."
        }
    }

@router.post("/api/diarization/transcribe")
async def diarization_transcribe(
    audio: UploadFile = File(..., description="Audio file (wav, mp3, m4a, etc.)"),

    # General
    language: str = Form("es-CL", description="Locale code (maps to Whisper language)."),
    model_size: str = Form("large-v3", description="Whisper model name (quality/speed trade-off)."),
    min_speakers: int = Form(1, description="Minimum expected speakers."),
    max_speakers: int = Form(2, description="Maximum expected speakers."),
    vad_threshold: float = Form(0.25, description="Voice activity threshold (0.1–0.9)."),

    # Preprocessing
    noise_reduce: bool = Form(True, description="Enable noise reduction."),
    reduction_db: int = Form(25, description="Noise reduction strength (0–40)."),
    voice_enhance: bool = Form(True, description="Band-pass + compression."),
    apply_gain: bool = Form(True, description="Loudness normalization."),
    target_lufs: float = Form(-16.0, description="Target LUFS loudness."),
    remove_silence: bool = Form(True, description="Trim silence before diarization."),
    silence_thresh: int = Form(-45, description="Silence threshold dBFS."),
    min_silence_len: int = Form(250, description="Minimum silence length (ms)."),

    # Whisper decoding controls
    beam_size: int = Form(5, description="Beam search width."),
    best_of: int = Form(5, description="Number of candidates when sampling."),
    whisper_temp: float = Form(0.0, description="Sampling temperature (0 = deterministic)."),
    temperature_increment_on_fallback: float = Form(0.2, description="Increment if retry triggered."),
    compression_ratio_threshold: float = Form(2.4, description="Retry if output too compressible."),
    logprob_threshold: float = Form(-1.0, description="Retry if avg logprob below (set very low to disable)."),
    no_speech_threshold: float = Form(0.6, description="Silence probability threshold."),
    condition_on_previous_text: bool = Form(False, description="Use previous text as context."),
    initial_prompt: str | None = Form(None, description="Optional priming text or vocab."),
    length_penalty: float = Form(1.0, description=">1 favors longer; <1 shorter."),
    patience: float | None = Form(None, description="Beam search patience (None=default)."),
    suppress_blank: bool = Form(True, description="Suppress blank tokens."),
    suppress_tokens: str = Form("-1", description="-1 for default; else comma token IDs."),
    word_timestamps: bool = Form(False, description="Enable per-word timestamps (slower)."),

    # Control
    keep_cache: bool = Form(True, description="Keep loaded models cached.")
):
    t_global = time.time()
    logger.info(f"[request] file={audio.filename} lang={language} model={model_size} speakers={min_speakers}-{max_speakers}")

    # Parse suppress_tokens
    if suppress_tokens.strip():
        if suppress_tokens.strip() == "-1":
            parsed_suppress_tokens = [-1]
        else:
            try:
                parsed_suppress_tokens = [int(x) for x in suppress_tokens.split(",") if x.strip()]
            except ValueError:
                parsed_suppress_tokens = [-1]
                logger.warning("[whisper] invalid suppress_tokens format; using default (-1)")
    else:
        parsed_suppress_tokens = [-1]

    try:
        # Save upload
        t_step = time.time()
        audio_path = os.path.join(settings.ORIGINALS_DIR, audio.filename)
        with open(audio_path, "wb") as f:
            content = await audio.read()
            f.write(content)
        save_elapsed = time.time() - t_step
        logger.info(f"[save] stored original {audio_path} size={len(content)}B elapsed={save_elapsed:.2f}s")

        # Convert to wav if needed
        if not audio_path.lower().endswith(".wav"):
            t_step = time.time()
            audio_segment = AudioSegment.from_file(audio_path)
            wav_path = audio_path + ".wav"
            audio_segment.export(wav_path, format="wav")
            os.remove(audio_path)
            audio_path = wav_path
            convert_elapsed = time.time() - t_step
            logger.info(f"[convert] -> {audio_path} elapsed={convert_elapsed:.2f}s")
        else:
            convert_elapsed = 0.0

        # Preprocess
        t_step = time.time()
        processed_path = apply_audio_treatments(audio_path, {
            "noise_reduce": noise_reduce,
            "reduction_db": reduction_db,
            "voice_enhance": voice_enhance,
            "apply_gain": apply_gain,
            "target_lufs": target_lufs,
            "remove_silence": remove_silence,
            "silence_thresh": silence_thresh,
            "min_silence_len": min_silence_len
        })
        preprocess_elapsed = time.time() - t_step
        logger.info(f"[prep] processed={processed_path} elapsed={preprocess_elapsed:.2f}s")

        # Diarization
        t_step = time.time()
        pipeline = model_manager.get_diarization_pipeline(settings.PYANNOTE_AUTH_TOKEN)
        pipeline.segmentation.threshold = vad_threshold
        pipeline.min_speakers = min_speakers
        pipeline.max_speakers = max_speakers
        diarization = pipeline(processed_path)
        diarization_elapsed = time.time() - t_step
        diar_segments = list(diarization.itertracks(yield_label=True))
        logger.info(f"[diarization] segments={len(diar_segments)} elapsed={diarization_elapsed:.2f}s")

        # Whisper model load
        t_step = time.time()
        model = model_manager.get_whisper_model(model_size)
        model_load_elapsed = time.time() - t_step
        logger.info(f"[whisper] loaded '{model_size}' elapsed={model_load_elapsed:.2f}s")

        # Transcribe per diarized segment
        full_audio = AudioSegment.from_wav(processed_path)
        segments = []
        transcription_elapsed_total = 0.0
        for idx, (turn, _, speaker) in enumerate(diar_segments, 1):
            seg_start_ms = int(turn.start * 1000)
            seg_end_ms = int(turn.end * 1000)
            segment_audio = full_audio[seg_start_ms:seg_end_ms]
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as seg_file:
                segment_audio.export(seg_file.name, format="wav")
                seg_path = seg_file.name
            t_seg = time.time()
            result = model.transcribe(
                seg_path,
                language=LANGUAGE_MAP.get(language, "es"),
                temperature=whisper_temp,
                beam_size=beam_size,
                best_of=best_of,
                compression_ratio_threshold=compression_ratio_threshold,
                logprob_threshold=logprob_threshold,  # fixed: pass as-is
                no_speech_threshold=no_speech_threshold,
                condition_on_previous_text=condition_on_previous_text,
                initial_prompt=initial_prompt,
                length_penalty=length_penalty,
                patience=patience,
                suppress_blank=suppress_blank,
                suppress_tokens=parsed_suppress_tokens,
                verbose=False,
                word_timestamps=word_timestamps
            )
            os.remove(seg_path)
            seg_elapsed = time.time() - t_seg
            transcription_elapsed_total += seg_elapsed
            text = post_process_chilean_spanish(result["text"])
            logger.info(f"[segment {idx}] speaker={speaker} {turn.start:.2f}-{turn.end:.2f}s chars={len(text)} elapsed={seg_elapsed:.2f}s")
            segments.append({
                "index": idx,
                "speaker": speaker,
                "start": float(turn.start),
                "end": float(turn.end),
                "duration": round(turn.end - turn.start, 3),
                "text": text
            })

        # Persist transcript
        transcript_id = f"transcript_{int(time.time())}"
        transcript_path = os.path.join(settings.TRANSCRIPT_DIR, f"{transcript_id}.json")
        with open(transcript_path, "w") as f:
            json.dump(segments, f, ensure_ascii=False)
        total_elapsed = time.time() - t_global
        logger.info(
            "[summary] file='%s' total=%.2fs save=%.2f convert=%.2f preprocess=%.2f diar=%.2f "
            "model_load=%.2f transcribe=%.2f segments=%d",
            audio.filename, total_elapsed, save_elapsed, convert_elapsed, preprocess_elapsed,
            diarization_elapsed, model_load_elapsed, transcription_elapsed_total, len(segments)
        )

        return JSONResponse({
            "transcript_id": transcript_id,
            "segments": segments,
            "timings": {
                "save_s": round(save_elapsed, 2),
                "convert_s": round(convert_elapsed, 2),
                "preprocess_s": round(preprocess_elapsed, 2),
                "diarization_s": round(diarization_elapsed, 2),
                "model_load_s": round(model_load_elapsed, 2),
                "transcription_s": round(transcription_elapsed_total, 2),
                "total_s": round(total_elapsed, 2)
            },
            "params": {
                "model_size": model_size,
                "language": language,
                "beam_size": beam_size,
                "best_of": best_of,
                "temperature": whisper_temp,
                "temperature_increment_on_fallback": temperature_increment_on_fallback,
                "compression_ratio_threshold": compression_ratio_threshold,
                "logprob_threshold": logprob_threshold,
                "no_speech_threshold": no_speech_threshold,
                "condition_on_previous_text": condition_on_previous_text,
                "initial_prompt": initial_prompt,
                "length_penalty": length_penalty,
                "patience": patience,
                "word_timestamps": word_timestamps,
                "noise_reduce": noise_reduce,
                "reduction_db": reduction_db,
                "voice_enhance": voice_enhance,
                "apply_gain": apply_gain,
                "target_lufs": target_lufs,
                "remove_silence": remove_silence,
                "silence_thresh": silence_thresh,
                "min_silence_len": min_silence_len
            }
        })

    except Exception as e:
        logger.exception("[error] diarization failure")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if 'processed_path' in locals() and os.path.exists(processed_path):
            os.remove(processed_path)
            logger.info("[cleanup] removed processed temp file")
        if not keep_cache:
            try:
                model_manager.clear_cache()
                logger.info("[cleanup] model caches cleared")
            except Exception:
                pass

@router.get("/models/whisper")
def list_whisper_models():
    return {"available_models": available_models()}