from typing import Optional

from ..llm.api_client import UniversalLLMClient

NLLB_CODE_TO_LANGUAGE = {
    "tam_Taml": "Tamil",
    "hin_Deva": "Hindi",
    "tel_Telu": "Telugu",
    "fra_Latn": "French",
    "deu_Latn": "German",
    "spa_Latn": "Spanish",
    "zho_Hans": "Chinese",
    "jpn_Jpan": "Japanese",
}


class Translator:
    """Text translator backed by any configured API LLM provider."""

    def __init__(self, model_name: Optional[str] = None, api_key: Optional[str] = None):
        self.explicit_model = model_name or None
        self.api_key = api_key
        self.llm_client = UniversalLLMClient(model_name=self.explicit_model, api_key=api_key)
        self.model_name = self.llm_client.model_name

    def _get_client(self) -> Optional[UniversalLLMClient]:
        if not self.llm_client.is_available:
            self.llm_client = UniversalLLMClient(model_name=self.explicit_model, api_key=self.api_key)
            self.model_name = self.llm_client.model_name
        return self.llm_client if self.llm_client.is_available else None

    def translate(self, text: str, target_lang_code: str) -> str:
        if not text:
            return ""

        client = self._get_client()
        if client is None:
            return f"[Translation Error: No API key is configured] {text}"

        target_language = NLLB_CODE_TO_LANGUAGE.get(target_lang_code, target_lang_code)

        try:
            system_prompt = (
                "You are a precise technical translator. Translate the provided text into "
                f"{target_language}. Preserve formatting and technical terms. Output only the translation."
            )
            translated = client.generate(text, system_prompt=system_prompt, temperature=0.1)
            return translated or text
        except Exception as e:
            return f"[Translation Error: {str(e)}] {text}"
