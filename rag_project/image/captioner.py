import base64
import io
from typing import Optional
from PIL import Image
import requests

from ..llm.api_client import (
    OPENAI_COMPATIBLE_PROVIDERS,
    create_gemini_sdk_client,
    create_openai_sdk_client,
    detect_provider_from_key,
    resolve_capability_config,
)
from ..rag_config import config
from ..utils.logger import logger


class ImageCaptioner:
    """Image captioner backed by any vision-capable API provider with metadata fallback."""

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
        self.model_name = self.explicit_model or "gpt-4o-mini"
        self._sdk_client = None
        self._init_provider()

    def _init_provider(self):
        if self.api_key:
            prov = (self.provider or detect_provider_from_key(self.api_key, self.base_url)).lower()
            self.provider = prov
            self.model_name = self.explicit_model or "gpt-4o-mini"
            self._sdk_client = self._build_client(prov, self.api_key, self.base_url)
            return

        vision_cfg = resolve_capability_config("vision")
        if not vision_cfg:
            self.provider = None
            self._sdk_client = None
            return

        self.provider = vision_cfg.provider
        self.api_key = vision_cfg.api_key
        self.base_url = vision_cfg.base_url
        self.model_name = self.explicit_model or vision_cfg.vision_model or vision_cfg.model
        self._sdk_client = self._build_client(vision_cfg.provider, vision_cfg.api_key, vision_cfg.base_url)

    @property
    def is_available(self) -> bool:
        if self._sdk_client is None:
            self._init_provider()
        return self._sdk_client is not None and bool(self.provider)

    @staticmethod
    def _build_client(provider: str, api_key: str, base_url: Optional[str]):
        if provider == "gemini":
            return create_gemini_sdk_client(api_key)
        if provider in OPENAI_COMPATIBLE_PROVIDERS:
            return create_openai_sdk_client(api_key, base_url=base_url)
        return api_key if provider == "anthropic" else None

    @staticmethod
    def _encode_image_jpeg(image: Image.Image) -> bytes:
        rgb_image = image.convert("RGB") if image.mode != "RGB" else image
        buf = io.BytesIO()
        rgb_image.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def generate_caption(
        self,
        image_input,
        prompt: str = "Describe this image in detail, including any visible text, charts, or key elements.",
        fallback_on_error: bool = True,
    ) -> str:
        """Generates descriptive caption using the configured vision API or image property fallback."""
        if isinstance(image_input, bytes):
            image = Image.open(io.BytesIO(image_input))
        else:
            image = image_input

        if self.is_available:
            try:
                jpeg_bytes = self._encode_image_jpeg(image)
                if self.provider == "gemini":
                    from google.genai import types
                    part = types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")
                    response = self._sdk_client.models.generate_content(
                        model=self.model_name,
                        contents=[prompt, part],
                        config=types.GenerateContentConfig(max_output_tokens=300, temperature=0.2),
                    )
                    if getattr(response, "text", None):
                        return response.text.strip()
                elif self.provider == "anthropic":
                    b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
                    url = f"{(self.base_url or 'https://api.anthropic.com/v1').rstrip('/')}/messages"
                    resp = requests.post(
                        url,
                        headers={
                            "x-api-key": self.api_key or "",
                            "anthropic-version": "2023-06-01",
                            "content-type": "application/json",
                        },
                        json={
                            "model": self.model_name,
                            "max_tokens": 300,
                            "messages": [{
                                "role": "user",
                                "content": [
                                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                                    {"type": "text", "text": prompt},
                                ],
                            }],
                        },
                        timeout=getattr(config, "LLM_TIMEOUT", 120),
                    )
                    resp.raise_for_status()
                    blocks = resp.json().get("content", [])
                    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
                    if text:
                        return text
                else:
                    b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
                    response = self._sdk_client.chat.completions.create(
                        model=self.model_name,
                        messages=[{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            ],
                        }],
                        max_tokens=300,
                        temperature=0.2,
                    )
                    if response.choices and response.choices[0].message.content:
                        return response.choices[0].message.content.strip()
            except Exception as e:
                logger.warning(f"API vision captioning ({self.provider}) failed: {e}")

        if not fallback_on_error:
            return ""

        w, h = image.size
        format_str = image.format or "JPEG"
        aspect = "landscape" if w > h else ("portrait" if h > w else "square")
        return f"An uploaded {aspect} {format_str} image ({w}x{h} pixels)."
