import os
from dotenv import load_dotenv

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(BASE_DIR)


def _env_str(name: str, default: str = "") -> str:
    val = os.getenv(name)
    return val.strip() if isinstance(val, str) else default


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _refresh_config_globals():
    global PERSIST_DIR, DATA_DIR, BOOKS_DIR, TEXTS_DIR, INDEX_ROOT, TEMP_INDEX_ROOT
    global CHUNK_STRATEGY, CHUNK_SIZE, CHUNK_OVERLAP
    global API_PROVIDER, API_KEY, API_BASE_URL, API_MODEL
    global OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL
    global OPENAI_EMBEDDING_MODEL, OPENAI_EMBEDDING_DIMENSIONS
    global OPENAI_RERANK_MODEL, OPENAI_VISION_MODEL, OPENAI_TRANSLATION_MODEL
    global OPENAI_STT_MODEL, OPENAI_TTS_MODEL, OPENAI_TTS_VOICE
    global HF_INFERENCE_BASE_URL, LLM_TIMEOUT
    global TOP_K, RETRIEVAL_MODE, HYBRID_ALPHA, RERANK_ENABLED, RERANK_MODEL_NAME, RERANK_TOP_N
    global OFFLINE_MODE, EMBEDDING_MODEL_TYPE, EMBEDDING_MODEL_NAME
    global ADMIN_USERNAME, ADMIN_PASSWORD, ADMIN_NAME, ADMIN_EMAIL
    global AUTH_MAX_ATTEMPTS, AUTH_LOCKOUT_SECONDS, AUTH_DB_PATH, USER_DIRECTORY_PATH
    global LOG_DB_PATH, APP_LOG_FILE, QUOTES_PATH, FACTS_PATH, FUN_FACTS_PATH
    global INCREMENTAL_INDEXING, INCREMENTAL_INDEXING_V2, SOURCE_REGISTRY_PATH
    global EMBEDDING_CACHE_ENABLED, RETRIEVAL_CACHE_ENABLED
    global VOICE_ENABLED

    # Data directories
    PERSIST_DIR = _env_str("PERSIST_DIR") or os.path.join(BASE_DIR, "rag_project", "data")
    DATA_DIR = _env_str("DATA_DIR") or os.path.join(PROJECT_ROOT, "dataset", "Knowledge_Base")
    BOOKS_DIR = os.path.join(DATA_DIR, "documents")
    TEXTS_DIR = os.path.join(DATA_DIR, "articles")

    os.makedirs(PERSIST_DIR, exist_ok=True)

    # Indexing Paths
    INDEX_ROOT = os.path.join(PERSIST_DIR, "indexes")
    TEMP_INDEX_ROOT = os.path.join(PERSIST_DIR, "temp_indexes")
    os.makedirs(INDEX_ROOT, exist_ok=True)
    os.makedirs(TEMP_INDEX_ROOT, exist_ok=True)

    # Preprocessing
    CHUNK_STRATEGY = _env_str("CHUNK_STRATEGY", "sentence_aware")
    CHUNK_SIZE = int(_env_str("CHUNK_SIZE", "400") or "400")
    CHUNK_OVERLAP = int(_env_str("CHUNK_OVERLAP", "80") or "80")

    # Universal API Settings (configured via .env or environment variables)
    API_PROVIDER = (_env_str("API_PROVIDER") or _env_str("LLM_PROVIDER")).lower()
    API_KEY = _env_str("API_KEY") or _env_str("LLM_API_KEY")
    API_BASE_URL = _env_str("API_BASE_URL") or _env_str("LLM_BASE_URL") or None
    API_MODEL = _env_str("API_MODEL") or _env_str("LLM_MODEL") or None

    OPENAI_API_KEY = _env_str("OPENAI_API_KEY")
    OPENAI_BASE_URL = _env_str("OPENAI_BASE_URL") or None
    OPENAI_MODEL = _env_str("OPENAI_MODEL", "gpt-4o-mini")
    OPENAI_EMBEDDING_MODEL = _env_str("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    OPENAI_EMBEDDING_DIMENSIONS = int(_env_str("OPENAI_EMBEDDING_DIMENSIONS", "1536") or "1536")
    OPENAI_RERANK_MODEL = _env_str("OPENAI_RERANK_MODEL", OPENAI_MODEL)
    OPENAI_VISION_MODEL = _env_str("OPENAI_VISION_MODEL", OPENAI_MODEL)
    OPENAI_TRANSLATION_MODEL = _env_str("OPENAI_TRANSLATION_MODEL", OPENAI_MODEL)
    OPENAI_STT_MODEL = _env_str("OPENAI_STT_MODEL", "whisper-1")
    OPENAI_TTS_MODEL = _env_str("OPENAI_TTS_MODEL", "tts-1")
    OPENAI_TTS_VOICE = _env_str("OPENAI_TTS_VOICE", "alloy")
    HF_INFERENCE_BASE_URL = _env_str(
        "HF_INFERENCE_BASE_URL",
        "https://router.huggingface.co/hf-inference/models",
    )
    LLM_TIMEOUT = int(_env_str("LLM_TIMEOUT", "120") or "120")

    # Retrieval
    TOP_K = int(_env_str("TOP_K", "10") or "10")
    RETRIEVAL_MODE = _env_str("RETRIEVAL_MODE", "hybrid")
    HYBRID_ALPHA = float(_env_str("HYBRID_ALPHA", "0.5") or "0.5")
    RERANK_ENABLED = _env_bool("RERANK_ENABLED", True)
    RERANK_MODEL_NAME = API_MODEL or ""
    RERANK_TOP_N = int(_env_str("RERANK_TOP_N", "5") or "5")

    # Model & Mode Settings
    OFFLINE_MODE = False
    EMBEDDING_MODEL_TYPE = "api"
    EMBEDDING_MODEL_NAME = _env_str("EMBEDDING_MODEL") or OPENAI_EMBEDDING_MODEL

    # Authentication & Bootstrap Admin Credentials (configured via .env / env vars only)
    ADMIN_USERNAME = _env_str("ADMIN_USERNAME")
    ADMIN_PASSWORD = _env_str("ADMIN_PASSWORD")
    ADMIN_NAME = _env_str("ADMIN_NAME", "Administrator")
    ADMIN_EMAIL = _env_str("ADMIN_EMAIL")
    AUTH_MAX_ATTEMPTS = int(_env_str("AUTH_MAX_ATTEMPTS", "5") or "5")
    AUTH_LOCKOUT_SECONDS = int(_env_str("AUTH_LOCKOUT_SECONDS", "300") or "300")
    AUTH_DB_PATH = _env_str("AUTH_DB_PATH") or os.path.join(PERSIST_DIR, "auth.db")
    USER_DIRECTORY_PATH = _env_str("USER_DIRECTORY_PATH") or os.path.join(PROJECT_ROOT, "user_directory.xlsx")

    # Logging
    LOG_DB_PATH = _env_str("LOG_DB_PATH") or os.path.join(PERSIST_DIR, "logs.db")
    APP_LOG_FILE = _env_str("APP_LOG_FILE") or os.path.join(PROJECT_ROOT, "logs", "app.log")

    # Dashboard Content
    QUOTES_PATH = os.path.join(PROJECT_ROOT, "content", "quotes.json")
    FACTS_PATH = os.path.join(PROJECT_ROOT, "content", "facts.json")
    FUN_FACTS_PATH = os.path.join(PROJECT_ROOT, "content", "fun_facts.json")

    # Indexing
    INCREMENTAL_INDEXING = _env_bool("INCREMENTAL_INDEXING", True)
    INCREMENTAL_INDEXING_V2 = _env_bool("INCREMENTAL_INDEXING_V2", True)
    SOURCE_REGISTRY_PATH = os.path.join(PERSIST_DIR, "source_registry.json")

    # Performance
    EMBEDDING_CACHE_ENABLED = _env_bool("EMBEDDING_CACHE_ENABLED", True)
    RETRIEVAL_CACHE_ENABLED = _env_bool("RETRIEVAL_CACHE_ENABLED", True)

    # Voice Settings
    VOICE_ENABLED = _env_bool("VOICE_ENABLED", True)


def load_api_env(override: bool = False):
    """Load environment variables from .env in project root (and rag_project fallback) and refresh config."""
    load_dotenv(os.path.join(PROJECT_ROOT, ".env"), override=override)
    load_dotenv(os.path.join(BASE_DIR, ".env"), override=override)
    _refresh_config_globals()


CHUNK_STRATEGY_MAP = {
    "csv": "row",
    "xlsx": "row",
    "json": "record",
    "pptx": "slide",
    "pdf": "sentence_aware",
    "docx": "sentence_aware",
    "txt": "sentence_aware",
    "md": "sentence_aware",
    "html": "sentence_aware",
    "image": "passthrough",
}

# Load environment variables from .env file in the project root
load_api_env(override=False)
