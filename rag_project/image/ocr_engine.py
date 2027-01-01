import re
from typing import Optional

from .captioner import ImageCaptioner


class OCREngine:
    """Extracts visible text from images using the configured Vision API provider."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self._captioner = ImageCaptioner(
            model_name=model_name,
            api_key=api_key,
            provider=provider,
            base_url=base_url,
        )

    @property
    def is_available(self) -> bool:
        return self._captioner.is_available

    def extract_text(self, image_input) -> str:
        """Extracts visible text from PIL Image or raw image bytes via the Vision API."""
        if not self.is_available:
            return ""

        extracted = self._captioner.generate_caption(
            image_input,
            prompt=(
                "Extract and transcribe all visible text from this image verbatim. "
                "Return only the extracted text, or an empty string if no readable text is present."
            ),
            fallback_on_error=False,
        )
        return self._clean_ocr_text(extracted)

    def _clean_ocr_text(self, text: str) -> str:
        if not text:
            return ""
        cleaned = re.sub(r'[^\x20-\x7E\n\r\t]', ' ', text)
        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        return "\n".join(lines)
