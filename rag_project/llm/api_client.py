import os
import json
from dataclasses import dataclass
from typing import Iterator, Optional, Dict, Any, List, Tuple

import requests

from ..base import BaseLLMClient
from ..rag_config import config
from ..utils.logger import logger

OPENAI_COMPATIBLE_PROVIDERS = {
    "openai",
    "groq",
    "openrouter",
    "deepseek",
    "mistral",
    "together",
    "xai",
    "huggingface",
    "custom",
}

PROVIDER_SPECS: Dict[str, Dict[str, Any]] = {
    "openai": {
        "env_keys": ("OPENAI_API_KEY",),
        "base_url_envs": ("OPENAI_BASE_URL",),
        "default_base_url": None,
        "model_envs": ("OPENAI_MODEL",),
        "default_model": "gpt-4o-mini",
        "embedding_model_envs": ("OPENAI_EMBEDDING_MODEL",),
        "default_embedding_model": "text-embedding-3-small",
        "embedding_dim": 1536,
        "vision_model": "gpt-4o-mini",
        "stt_model": "whisper-1",
        "tts_model": "tts-1",
        "supports_embeddings": True,
        "supports_vision": True,
        "supports_stt": True,
        "supports_tts": True,
    },
    "gemini": {
        "env_keys": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "base_url_envs": (),
        "default_base_url": None,
        "model_envs": ("GEMINI_MODEL",),
        "default_model": "gemini-3.5-flash-lite",
        "embedding_model_envs": ("GEMINI_EMBEDDING_MODEL",),
        "default_embedding_model": "gemini-embedding-001",
        "embedding_dim": 3072,
        "vision_model": "gemini-3.5-flash-lite",
        "stt_model": "gemini-3.5-flash-lite",
        "tts_model": None,
        "supports_embeddings": True,
        "supports_vision": True,
        "supports_stt": True,
        "supports_tts": False,
    },
    "groq": {
        "env_keys": ("GROQ_API_KEY",),
        "base_url_envs": ("GROQ_BASE_URL",),
        "default_base_url": "https://api.groq.com/openai/v1",
        "model_envs": ("GROQ_MODEL",),
        "default_model": "llama-3.3-70b-versatile",
        "embedding_model_envs": (),
        "default_embedding_model": None,
        "embedding_dim": None,
        "vision_model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "stt_model": "whisper-large-v3-turbo",
        "tts_model": None,
        "supports_embeddings": False,
        "supports_vision": True,
        "supports_stt": True,
        "supports_tts": False,
    },
    "anthropic": {
        "env_keys": ("ANTHROPIC_API_KEY",),
        "base_url_envs": ("ANTHROPIC_BASE_URL",),
        "default_base_url": "https://api.anthropic.com/v1",
        "model_envs": ("ANTHROPIC_MODEL",),
        "default_model": "claude-3-5-haiku-latest",
        "embedding_model_envs": (),
        "default_embedding_model": None,
        "embedding_dim": None,
        "vision_model": "claude-3-5-haiku-latest",
        "stt_model": None,
        "tts_model": None,
        "supports_embeddings": False,
        "supports_vision": True,
        "supports_stt": False,
        "supports_tts": False,
    },
    "openrouter": {
        "env_keys": ("OPENROUTER_API_KEY",),
        "base_url_envs": ("OPENROUTER_BASE_URL",),
        "default_base_url": "https://openrouter.ai/api/v1",
        "model_envs": ("OPENROUTER_MODEL",),
        "default_model": "openai/gpt-4o-mini",
        "embedding_model_envs": ("OPENROUTER_EMBEDDING_MODEL",),
        "default_embedding_model": "openai/text-embedding-3-small",
        "embedding_dim": 1536,
        "vision_model": "openai/gpt-4o-mini",
        "stt_model": None,
        "tts_model": None,
        "supports_embeddings": True,
        "supports_vision": True,
        "supports_stt": False,
        "supports_tts": False,
    },
    "deepseek": {
        "env_keys": ("DEEPSEEK_API_KEY",),
        "base_url_envs": ("DEEPSEEK_BASE_URL",),
        "default_base_url": "https://api.deepseek.com/v1",
        "model_envs": ("DEEPSEEK_MODEL",),
        "default_model": "deepseek-chat",
        "embedding_model_envs": (),
        "default_embedding_model": None,
        "embedding_dim": None,
        "vision_model": None,
        "stt_model": None,
        "tts_model": None,
        "supports_embeddings": False,
        "supports_vision": False,
        "supports_stt": False,
        "supports_tts": False,
    },
    "mistral": {
        "env_keys": ("MISTRAL_API_KEY",),
        "base_url_envs": ("MISTRAL_BASE_URL",),
        "default_base_url": "https://api.mistral.ai/v1",
        "model_envs": ("MISTRAL_MODEL",),
        "default_model": "mistral-small-latest",
        "embedding_model_envs": ("MISTRAL_EMBEDDING_MODEL",),
        "default_embedding_model": "mistral-embed",
        "embedding_dim": 1024,
        "vision_model": "pixtral-12b-2409",
        "stt_model": None,
        "tts_model": None,
        "supports_embeddings": True,
        "supports_vision": True,
        "supports_stt": False,
        "supports_tts": False,
    },
    "together": {
        "env_keys": ("TOGETHER_API_KEY",),
        "base_url_envs": ("TOGETHER_BASE_URL",),
        "default_base_url": "https://api.together.xyz/v1",
        "model_envs": ("TOGETHER_MODEL",),
        "default_model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "embedding_model_envs": ("TOGETHER_EMBEDDING_MODEL",),
        "default_embedding_model": "BAAI/bge-base-en-v1.5",
        "embedding_dim": 768,
        "vision_model": "meta-llama/Llama-Vision-Free",
        "stt_model": None,
        "tts_model": None,
        "supports_embeddings": True,
        "supports_vision": True,
        "supports_stt": False,
        "supports_tts": False,
    },
    "xai": {
        "env_keys": ("XAI_API_KEY",),
        "base_url_envs": ("XAI_BASE_URL",),
        "default_base_url": "https://api.x.ai/v1",
        "model_envs": ("XAI_MODEL",),
        "default_model": "grok-2-latest",
        "embedding_model_envs": (),
        "default_embedding_model": None,
        "embedding_dim": None,
        "vision_model": "grok-2-vision-latest",
        "stt_model": None,
        "tts_model": None,
        "supports_embeddings": False,
        "supports_vision": True,
        "supports_stt": False,
        "supports_tts": False,
    },
    "huggingface": {
        "env_keys": ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HUGGINGFACE_API_KEY"),
        "base_url_envs": ("HF_BASE_URL",),
        "default_base_url": "https://router.huggingface.co/v1",
        "model_envs": ("HF_MODEL",),
        "default_model": "Qwen/Qwen2.5-7B-Instruct",
        "embedding_model_envs": ("HF_EMBEDDING_MODEL",),
        "default_embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dim": 384,
        "vision_model": None,
        "stt_model": None,
        "tts_model": None,
        "supports_embeddings": True,
        "supports_vision": False,
        "supports_stt": False,
        "supports_tts": False,
    },
    "custom": {
        "env_keys": ("API_KEY", "LLM_API_KEY"),
        "base_url_envs": ("API_BASE_URL", "LLM_BASE_URL", "OPENAI_BASE_URL"),
        "default_base_url": None,
        "model_envs": ("API_MODEL", "LLM_MODEL", "OPENAI_MODEL"),
        "default_model": "gpt-4o-mini",
        "embedding_model_envs": ("EMBEDDING_MODEL", "OPENAI_EMBEDDING_MODEL"),
        "default_embedding_model": "text-embedding-3-small",
        "embedding_dim": 1536,
        "vision_model": None,
        "stt_model": "whisper-1",
        "tts_model": "tts-1",
        "supports_embeddings": True,
        "supports_vision": True,
        "supports_stt": True,
        "supports_tts": True,
    },
}

PROVIDER_PRIORITY = (
    "openai",
    "gemini",
    "groq",
    "anthropic",
    "openrouter",
    "deepseek",
    "mistral",
    "together",
    "xai",
    "huggingface",
    "custom",
)


@dataclass
class ResolvedAPIConfig:
    provider: str
    api_key: str
    base_url: Optional[str]
    model: str
    embedding_model: Optional[str]
    embedding_dim: int
    vision_model: Optional[str]
    stt_model: Optional[str]
    tts_model: Optional[str]
    supports_embeddings: bool
    supports_vision: bool
    supports_stt: bool
    supports_tts: bool


def _clean_env(name: str) -> Optional[str]:
    val = os.getenv(name)
    if val is None:
        val = getattr(config, name, None)
    if isinstance(val, str):
        val = val.strip()
    return val or None


def _first_env(names: Tuple[str, ...]) -> Optional[str]:
    for name in names:
        val = _clean_env(name)
        if val:
            return val
    return None


def detect_provider_from_key(api_key: str, base_url: Optional[str] = None) -> str:
    """Infer API provider from an API key prefix or base URL."""
    if base_url:
        low_url = base_url.lower()
        for candidate in ("groq", "openrouter", "deepseek", "mistral", "together", "xai", "anthropic", "huggingface"):
            if candidate in low_url:
                return candidate
        if "generativelanguage.googleapis.com" in low_url:
            return "gemini"
        if "api.openai.com" in low_url:
            return "openai"
        return "custom"

    key = api_key.strip()
    if key.startswith("AIza"):
        return "gemini"
    if key.startswith("gsk_"):
        return "groq"
    if key.startswith("sk-ant-"):
        return "anthropic"
    if key.startswith("sk-or-"):
        return "openrouter"
    if key.startswith("hf_"):
        return "huggingface"
    if key.startswith("xai-"):
        return "xai"
    return "openai"


def _build_provider_config(
    provider: str,
    api_key: str,
    base_url_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> ResolvedAPIConfig:
    spec = PROVIDER_SPECS.get(provider, PROVIDER_SPECS["custom"])
    base_url = (
        base_url_override
        or _first_env(spec["base_url_envs"])
        or _clean_env("API_BASE_URL")
        or _clean_env("LLM_BASE_URL")
        or spec["default_base_url"]
    )
    model = (
        model_override
        or _first_env(spec["model_envs"])
        or _clean_env("API_MODEL")
        or _clean_env("LLM_MODEL")
        or spec["default_model"]
    )
    embedding_model = (
        _clean_env("EMBEDDING_MODEL")
        or _first_env(spec["embedding_model_envs"])
        or spec["default_embedding_model"]
    )
    vision_model = _clean_env("VISION_MODEL") or spec["vision_model"] or model
    stt_model = _clean_env("STT_MODEL") or spec["stt_model"]
    tts_model = _clean_env("TTS_MODEL") or spec["tts_model"]
    embedding_dim = int(_clean_env("EMBEDDING_DIMENSIONS") or spec["embedding_dim"] or 1536)

    supports_embeddings = bool(spec["supports_embeddings"] or _clean_env("EMBEDDING_MODEL"))
    supports_vision = bool(spec["supports_vision"] or _clean_env("VISION_MODEL"))
    supports_stt = bool(spec["supports_stt"] or _clean_env("STT_MODEL"))
    supports_tts = bool(spec["supports_tts"] or _clean_env("TTS_MODEL"))

    return ResolvedAPIConfig(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
        vision_model=vision_model,
        stt_model=stt_model,
        tts_model=tts_model,
        supports_embeddings=supports_embeddings,
        supports_vision=supports_vision,
        supports_stt=supports_stt,
        supports_tts=supports_tts,
    )


def get_configured_api_configs() -> List[ResolvedAPIConfig]:
    """Return all configured API provider configs ordered by explicit preference then priority."""
    preferred = (_clean_env("API_PROVIDER") or _clean_env("LLM_PROVIDER") or "").lower()
    configs: List[ResolvedAPIConfig] = []
    seen_keys: set = set()

    # 1. Generic API_KEY / LLM_API_KEY takes top priority if set
    generic_key = _first_env(("API_KEY", "LLM_API_KEY"))
    generic_base = _first_env(("API_BASE_URL", "LLM_BASE_URL"))
    if generic_key:
        provider = preferred if preferred in PROVIDER_SPECS else detect_provider_from_key(generic_key, generic_base)
        configs.append(_build_provider_config(provider, generic_key, base_url_override=generic_base))
        seen_keys.add((provider, generic_key))

    # 2. Provider-specific keys, placing preferred provider first if given
    ordered_providers = list(PROVIDER_PRIORITY)
    if preferred in ordered_providers:
        ordered_providers.remove(preferred)
        ordered_providers.insert(0, preferred)

    for provider in ordered_providers:
        if provider == "custom":
            continue
        spec = PROVIDER_SPECS[provider]
        key = _first_env(spec["env_keys"])
        if key and (provider, key) not in seen_keys:
            configs.append(_build_provider_config(provider, key))
            seen_keys.add((provider, key))

    return configs


def resolve_capability_config(capability: str = "llm") -> Optional[ResolvedAPIConfig]:
    """
    Resolve the best configured API provider for a capability:
    'llm', 'embeddings', 'rerank', 'vision', 'translation', 'stt', or 'tts'.
    """
    if capability == "embeddings":
        emb_key = _clean_env("EMBEDDING_API_KEY")
        if emb_key:
            emb_base = _clean_env("EMBEDDING_BASE_URL")
            emb_provider = (_clean_env("EMBEDDING_PROVIDER") or "").lower()
            if emb_provider not in PROVIDER_SPECS:
                emb_provider = detect_provider_from_key(emb_key, emb_base)
            return _build_provider_config(emb_provider, emb_key, base_url_override=emb_base)

    if capability in ("stt", "tts", "vision"):
        cap_key = _clean_env(f"{capability.upper()}_API_KEY")
        if cap_key:
            cap_base = _clean_env(f"{capability.upper()}_BASE_URL")
            cap_provider = (_clean_env(f"{capability.upper()}_PROVIDER") or "").lower()
            if cap_provider not in PROVIDER_SPECS:
                cap_provider = detect_provider_from_key(cap_key, cap_base)
            return _build_provider_config(cap_provider, cap_key, base_url_override=cap_base)

    all_configs = get_configured_api_configs()
    if not all_configs:
        return None

    flag_map = {
        "embeddings": "supports_embeddings",
        "vision": "supports_vision",
        "stt": "supports_stt",
        "tts": "supports_tts",
    }
    flag = flag_map.get(capability)
    if flag:
        for cfg in all_configs:
            if getattr(cfg, flag, False):
                return cfg
        return None

    return all_configs[0]


def create_openai_sdk_client(api_key: str, base_url: Optional[str] = None, timeout: Optional[float] = None):
    """Create an OpenAI SDK client for OpenAI or any OpenAI-compatible provider."""
    try:
        from openai import OpenAI
    except ImportError:
        logger.error("The 'openai' package is not installed. Run: pip install openai")
        return None

    kwargs: Dict[str, Any] = {
        "api_key": api_key,
        "timeout": timeout or getattr(config, "LLM_TIMEOUT", 120),
    }
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def create_gemini_sdk_client(api_key: str):
    """Create a Google GenAI SDK client."""
    try:
        from google import genai
    except ImportError:
        logger.error("The 'google-genai' package is not installed.")
        return None
    return genai.Client(api_key=api_key)


class UniversalLLMClient(BaseLLMClient):
    """Unified LLM client supporting OpenAI-compatible endpoints, Google Gemini, and Anthropic."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 768,
        temperature: float = 0.2,
        timeout: Optional[int] = None,
        api_config: Optional[ResolvedAPIConfig] = None,
    ):
        resolved = api_config
        if resolved is None:
            if api_key:
                prov = (provider or detect_provider_from_key(api_key, base_url)).lower()
                resolved = _build_provider_config(prov, api_key, base_url_override=base_url, model_override=model_name)
            elif provider and provider in PROVIDER_SPECS:
                for cfg in get_configured_api_configs():
                    if cfg.provider == provider:
                        resolved = cfg
                        break
            else:
                resolved = resolve_capability_config("llm")

        self.api_config = resolved
        self.provider = resolved.provider if resolved else (provider or "none")
        self.model_name = model_name or (resolved.model if resolved else "gpt-4o-mini")
        self.api_key = resolved.api_key if resolved else None
        self.base_url = base_url or (resolved.base_url if resolved else None)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout or getattr(config, "LLM_TIMEOUT", 120)
        self._sdk_client = self._init_sdk_client()

    def _init_sdk_client(self):
        if not self.api_key:
            return None
        if self.provider == "gemini":
            return create_gemini_sdk_client(self.api_key)
        if self.provider in OPENAI_COMPATIBLE_PROVIDERS:
            return create_openai_sdk_client(self.api_key, self.base_url, self.timeout)
        return self.api_key  # Anthropic uses direct HTTP requests

    @property
    def is_available(self) -> bool:
        return bool(self.api_key and self._sdk_client is not None)

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model_name}"

    def _resolve_generation_args(self, **kwargs) -> Dict[str, Any]:
        return {
            "max_tokens": kwargs.get("max_tokens", kwargs.get("num_predict", self.max_tokens)),
            "temperature": kwargs.get("temperature", self.temperature),
            "top_p": kwargs.get("top_p"),
            "stop": kwargs.get("stop"),
            "response_format": kwargs.get("response_format"),
            "system_prompt": kwargs.get("system_prompt"),
        }

    def _openai_params(self, prompt: str, stream: bool, args: Dict[str, Any]) -> Dict[str, Any]:
        messages = []
        if args["system_prompt"]:
            messages.append({"role": "system", "content": args["system_prompt"]})
        messages.append({"role": "user", "content": prompt})

        model_lower = self.model_name.lower()
        is_reasoning = model_lower.startswith(("o1", "o3", "o4", "gpt-5"))
        params: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": stream,
        }
        if args["max_tokens"] is not None:
            token_key = "max_completion_tokens" if is_reasoning else "max_tokens"
            params[token_key] = int(args["max_tokens"])
        if not is_reasoning and args["temperature"] is not None:
            params["temperature"] = float(args["temperature"])
        if args["top_p"] is not None:
            params["top_p"] = float(args["top_p"])
        if args["stop"] is not None:
            params["stop"] = args["stop"]
        if args["response_format"] is not None and self.provider == "openai":
            params["response_format"] = args["response_format"]
        return params

    def _gemini_config(self, args: Dict[str, Any]):
        from google.genai import types

        cfg: Dict[str, Any] = {}
        if args["system_prompt"]:
            cfg["system_instruction"] = args["system_prompt"]
        if args["max_tokens"] is not None:
            cfg["max_output_tokens"] = int(args["max_tokens"])
        if args["temperature"] is not None:
            cfg["temperature"] = float(args["temperature"])
        if args["top_p"] is not None:
            cfg["top_p"] = float(args["top_p"])
        if args["stop"]:
            cfg["stop_sequences"] = [args["stop"]] if isinstance(args["stop"], str) else list(args["stop"])
        if args["response_format"] and args["response_format"].get("type") == "json_object":
            cfg["response_mime_type"] = "application/json"
        return types.GenerateContentConfig(**cfg) if cfg else None

    def _anthropic_headers(self) -> Dict[str, str]:
        return {
            "x-api-key": self.api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

    def _anthropic_payload(self, prompt: str, stream: bool, args: Dict[str, Any]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": int(args["max_tokens"] or 768),
            "messages": [{"role": "user", "content": prompt}],
            "stream": stream,
        }
        if args["system_prompt"]:
            payload["system"] = args["system_prompt"]
        if args["temperature"] is not None:
            payload["temperature"] = float(args["temperature"])
        if args["top_p"] is not None:
            payload["top_p"] = float(args["top_p"])
        if args["stop"]:
            payload["stop_sequences"] = [args["stop"]] if isinstance(args["stop"], str) else list(args["stop"])
        return payload

    def stream_generate(self, prompt: str, **kwargs) -> Iterator[str]:
        """Stream generated text chunks from the configured API provider."""
        if not self.is_available:
            raise RuntimeError("No API key is configured.")

        args = self._resolve_generation_args(**kwargs)

        if self.provider == "gemini":
            gen_cfg = self._gemini_config(args)
            for chunk in self._sdk_client.models.generate_content_stream(
                model=self.model_name,
                contents=prompt,
                config=gen_cfg,
            ):
                text = getattr(chunk, "text", None)
                if text:
                    yield text
            return

        if self.provider == "anthropic":
            url = f"{(self.base_url or 'https://api.anthropic.com/v1').rstrip('/')}/messages"
            payload = self._anthropic_payload(prompt, stream=True, args=args)
            with requests.post(
                url,
                headers=self._anthropic_headers(),
                json=payload,
                stream=True,
                timeout=self.timeout,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    event = json.loads(data_str)
                    if event.get("type") == "content_block_delta":
                        delta = event.get("delta", {})
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            yield delta["text"]
            return

        params = self._openai_params(prompt, stream=True, args=args)
        stream = self._sdk_client.chat.completions.create(**params)
        for chunk in stream:
            if not chunk.choices:
                continue
            content = getattr(chunk.choices[0].delta, "content", None)
            if content:
                yield content

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a complete response from the configured API provider."""
        if not self.is_available:
            raise RuntimeError("No API key is configured.")

        args = self._resolve_generation_args(**kwargs)

        if self.provider == "gemini":
            gen_cfg = self._gemini_config(args)
            response = self._sdk_client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=gen_cfg,
            )
            return (getattr(response, "text", None) or "").strip()

        if self.provider == "anthropic":
            url = f"{(self.base_url or 'https://api.anthropic.com/v1').rstrip('/')}/messages"
            payload = self._anthropic_payload(prompt, stream=False, args=args)
            resp = requests.post(url, headers=self._anthropic_headers(), json=payload, timeout=self.timeout)
            resp.raise_for_status()
            blocks = resp.json().get("content", [])
            return "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()

        params = self._openai_params(prompt, stream=False, args=args)
        response = self._sdk_client.chat.completions.create(**params)
        if not response.choices:
            return ""
        return (response.choices[0].message.content or "").strip()
