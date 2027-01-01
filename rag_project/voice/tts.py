import re
from typing import Optional
import streamlit as st

from ..llm.api_client import (
    OPENAI_COMPATIBLE_PROVIDERS,
    create_openai_sdk_client,
    detect_provider_from_key,
    resolve_capability_config,
)
from ..rag_config import config
from ..utils.logger import logger


def clean_for_tts(text: str) -> str:
    """
    7.4 Cleans markdown, code blocks, and citation markers from LLM output for TTS playback.
    """
    if not text:
        return ""
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    text = re.sub(r'`[^`]+`', '', text)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    text = re.sub(r'#+\s', '', text)
    text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)
    text = re.sub(r'>\s', '', text)
    text = re.sub(r'[-*]\s', '', text)
    text = re.sub(r'\n+', ' ', text).strip()
    return text


class TTSManager:
    """Text-to-speech manager backed by TTS-capable API providers with Web Speech API fallback."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        voice: Optional[str] = None,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.explicit_model = model_name or None
        self.voice = voice or getattr(config, "OPENAI_TTS_VOICE", "alloy")
        self.api_key = api_key
        self.provider = provider
        self.base_url = base_url
        self.model_name = self.explicit_model or getattr(config, "OPENAI_TTS_MODEL", "tts-1")
        self.client = None
        self._init_provider()

    def _init_provider(self):
        if self.api_key:
            prov = (self.provider or detect_provider_from_key(self.api_key, self.base_url)).lower()
            self.provider = prov
            if prov in OPENAI_COMPATIBLE_PROVIDERS:
                self.client = create_openai_sdk_client(self.api_key, base_url=self.base_url)
            return

        tts_cfg = resolve_capability_config("tts")
        if not tts_cfg or not tts_cfg.tts_model:
            self.provider = None
            self.client = None
            return

        self.provider = tts_cfg.provider
        self.api_key = tts_cfg.api_key
        self.base_url = tts_cfg.base_url
        self.model_name = self.explicit_model or tts_cfg.tts_model
        if tts_cfg.provider in OPENAI_COMPATIBLE_PROVIDERS:
            self.client = create_openai_sdk_client(tts_cfg.api_key, base_url=tts_cfg.base_url)

    @property
    def is_available(self) -> bool:
        if self.client is None:
            self._init_provider()
        return self.client is not None

    def stop_speech(self):
        """7.5 Cancels any ongoing browser speech playback."""
        try:
            st.components.v1.html(
                """
                <script>
                    if ('speechSynthesis' in window) {
                        window.speechSynthesis.cancel();
                    }
                </script>
                """,
                height=1
            )
        except Exception:
            pass

    def synthesize(self, text: str) -> Optional[bytes]:
        """Synthesizes MP3 audio bytes when a TTS-capable API provider is configured."""
        cleaned_text = clean_for_tts(text)
        if not cleaned_text or not self.is_available:
            return None

        try:
            response = self.client.audio.speech.create(
                model=self.model_name,
                voice=self.voice,
                input=cleaned_text[:4096],
                response_format="mp3",
            )
            return response.content
        except Exception as e:
            logger.error(f"API TTS synthesis error ({self.provider}): {e}")
            return None

    def text_to_speech(self, text: str) -> Optional[bytes]:
        """Synthesizes speech via API if supported, otherwise uses Browser Web Speech API."""
        if not text:
            return None

        cleaned_text = clean_for_tts(text)
        if not cleaned_text:
            return None

        audio_bytes = self.synthesize(cleaned_text)
        if audio_bytes:
            try:
                st.audio(audio_bytes, format="audio/mp3", autoplay=True)
            except Exception:
                pass
            return audio_bytes

        try:
            js_text = cleaned_text.replace("\\", "\\\\").replace("'", "\\'").replace('"', '\\"').replace("\n", " ")
            st.components.v1.html(
                f"""
                <script>
                    if ('speechSynthesis' in window) {{
                        window.speechSynthesis.cancel();
                        var msg = new SpeechSynthesisUtterance('{js_text}');
                        msg.rate = 1.0;
                        msg.pitch = 1.0;
                        window.speechSynthesis.speak(msg);
                    }}
                </script>
                """,
                height=1
            )
        except Exception:
            pass

        return None
