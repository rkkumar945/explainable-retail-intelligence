"""Phase 8: Memory-efficient Hindi + English Voice Agent (faster-whisper STT + edge-tts / pyttsx3 TTS)."""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from src.explain.reason_engine import ReasonEngine
from src.utils.logging_config import get_logger, load_config

logger = get_logger(__name__)

_WHISPER_MODEL = None


def _get_whisper_model(model_size: str = "base", compute_type: str = "int8"):
    """Lazy-load faster-whisper on CPU int8 to keep idle RAM low."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        from faster_whisper import WhisperModel

        logger.info("Loading faster-whisper model=%s (CPU, %s)...", model_size, compute_type)
        _WHISPER_MODEL = WhisperModel(model_size, device="cpu", compute_type=compute_type, cpu_threads=4)
    return _WHISPER_MODEL


def transcribe_audio_bytes(
    audio_bytes: bytes,
    model_size: str = "base",
    compute_type: str = "int8",
) -> str:
    """Transcribe WAV/WebM audio bytes in Hindi or English using faster-whisper."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = Path(tmp.name)

    try:
        model = _get_whisper_model(model_size=model_size, compute_type=compute_type)
        segments, _ = model.transcribe(str(tmp_path), beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        logger.info("Transcribed audio: %s", text)
        return text
    finally:
        tmp_path.unlink(missing_ok=True)


async def _edge_tts_async(text: str, voice: str, out_path: str) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(out_path)


def synthesize_speech(
    text: str,
    lang: str = "en",
    output_path: Optional[str | Path] = None,
    config_path: str | Path = "config.yaml",
) -> Optional[Path]:
    """Convert text to speech using edge-tts (online) with offline pyttsx3 fallback."""
    cfg = load_config(config_path)
    voice_cfg = cfg["voice"]
    voice_name = voice_cfg["tts_voice_hi"] if lang == "hi" else voice_cfg["tts_voice_en"]

    if output_path is None:
        fd, tmp_name = tempfile.mkstemp(suffix=".mp3")
        Path(tmp_name).unlink(missing_ok=True)
        out = Path(tmp_name)
    else:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

    # 1. Try edge-tts (natural Hindi/English neural voices)
    try:
        asyncio.run(_edge_tts_async(text, voice_name, str(out)))
        if out.exists() and out.stat().st_size > 0:
            logger.info("Synthesized speech via edge-tts (%s) -> %s", voice_name, out)
            return out
    except Exception as exc:
        logger.warning("edge-tts failed (%s); falling back to offline pyttsx3.", exc)

    # 2. Offline fallback via pyttsx3 (Windows SAPI5 / Linux espeak)
    wav_out = out.with_suffix(".wav")
    try:
        import pyttsx3

        engine = pyttsx3.init()
        if lang == "hi":
            for v in engine.getProperty("voices"):
                if "hindi" in v.name.lower() or "hi-in" in v.id.lower() or "hemant" in v.name.lower() or "kalpana" in v.name.lower():
                    engine.setProperty("voice", v.id)
                    break
        engine.save_to_file(text, str(wav_out))
        engine.runAndWait()
        if wav_out.exists() and wav_out.stat().st_size > 0:
            logger.info("Synthesized speech via offline pyttsx3 -> %s", wav_out)
            return wav_out
    except Exception as exc:
        logger.warning("Offline pyttsx3 TTS unavailable (%s).", exc)

    return None


class VoiceRetailAgent:
    """End-to-end voice/text agent connecting speech/text input -> ReasonEngine -> TTS."""

    def __init__(self, config_path: str | Path = "config.yaml") -> None:
        self.config_path = config_path
        self.engine = ReasonEngine(config_path)

    def ask(
        self,
        text_query: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        lang: str = "en",
        speak: bool = False,
    ) -> Dict[str, Any]:
        """Answer a spoken or typed question with WHAT, WHY, chart, and optional audio."""
        query = (text_query or "").strip()
        if not query and audio_bytes:
            query = transcribe_audio_bytes(audio_bytes)
        if not query:
            query = "total profit and loss"

        res = self.engine.answer(query, lang=lang)
        ans = res["answer_hi"] if lang == "hi" else res["answer_en"]
        why = res["reasoning_hi"] if lang == "hi" else res["reasoning_en"]
        res["spoken_text"] = f"{ans} {why}"
        res["audio_path"] = synthesize_speech(res["spoken_text"], lang=lang, config_path=self.config_path) if speak else None
        return res
