import io
from typing import Optional

from ..llm.api_client import (
    OPENAI_COMPATIBLE_PROVIDERS,
    create_gemini_sdk_client,
    create_openai_sdk_client,
    detect_provider_from_key,
    resolve_capability_config,
)
from ..utils.logger import logger

AUDIO_MIME_TYPES = {
    ".webm": "audio/webm",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
}


class STTManager:
    """Speech-to-text manager backed by any STT-capable API provider (OpenAI, Groq, Gemini, or custom)."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.explicit_model = model_name or None
        self.api_key = api_key
        self.provider = provider
        self.base_url = base_url
        self.model_name = self.explicit_model or "whisper-1"
        self.client = None
        self._init_provider()

    def _init_provider(self):
        if self.api_key:
            prov = (self.provider or detect_provider_from_key(self.api_key, self.base_url)).lower()
            self.provider = prov
            self.model_name = self.explicit_model or ("whisper-large-v3-turbo" if prov == "groq" else "whisper-1")
            self.client = self._build_client(prov, self.api_key, self.base_url)
            return

        stt_cfg = resolve_capability_config("stt")
        if not stt_cfg or not stt_cfg.stt_model:
            self.provider = None
            self.client = None
            return

        self.provider = stt_cfg.provider
        self.api_key = stt_cfg.api_key
        self.base_url = stt_cfg.base_url
        self.model_name = self.explicit_model or stt_cfg.stt_model
        self.client = self._build_client(stt_cfg.provider, stt_cfg.api_key, stt_cfg.base_url)

    @staticmethod
    def _build_client(provider: str, api_key: str, base_url: Optional[str]):
        if provider == "gemini":
            return create_gemini_sdk_client(api_key)
        if provider == "huggingface":
            return None
        if provider in OPENAI_COMPATIBLE_PROVIDERS:
            return create_openai_sdk_client(api_key, base_url=base_url)
        return None

    @property
    def is_available(self) -> bool:
        if self.client is None:
            self._init_provider()
        return self.client is not None

    @staticmethod
    def _detect_audio_suffix(audio_bytes: bytes) -> Optional[str]:
        if len(audio_bytes) >= 4 and audio_bytes[:4] == b"\x1aE\xdf\xa3":
            return ".webm"
        if len(audio_bytes) >= 4 and audio_bytes[:4] == b"RIFF":
            return ".wav"
        if len(audio_bytes) >= 4 and audio_bytes[:4] == b"OggS":
            return ".ogg"
        if len(audio_bytes) >= 3 and (audio_bytes[:3] == b"ID3" or audio_bytes[:2] == b"\xff\xfb"):
            return ".mp3"
        if len(audio_bytes) >= 8 and audio_bytes[4:8] == b"ftyp":
            return ".m4a"
        return None

    def transcribe(self, audio_bytes: bytes, language: Optional[str] = None) -> Optional[str]:
        """Transcribes audio bytes to text using the configured STT API provider."""
        if not self.is_available:
            return "STT Error: No STT-capable API key is configured."

        suffix = self._detect_audio_suffix(audio_bytes)
        if not suffix:
            return "STT Error: Unsupported audio format or missing header."

        try:
            if self.provider == "gemini":
                from google.genai import types
                mime_type = AUDIO_MIME_TYPES.get(suffix, "audio/wav")
                prompt = "Transcribe the spoken audio accurately. Output only the transcription."
                if language:
                    prompt = f"Transcribe the spoken audio accurately (language: {language}). Output only the transcription."
                part = types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=[prompt, part],
                )
                return (getattr(response, "text", None) or "").strip()

            audio_file = io.BytesIO(audio_bytes)
            audio_file.name = f"recording{suffix}"

            params = {
                "model": self.model_name,
                "file": audio_file,
            }
            if language:
                params["language"] = language

            response = self.client.audio.transcriptions.create(**params)
            text = getattr(response, "text", None)
            if text is None and isinstance(response, str):
                text = response
            return (text or "").strip()
        except Exception as e:
            logger.error(f"API transcription error ({self.provider}): {e}")
            return f"STT Error: {str(e)}"
