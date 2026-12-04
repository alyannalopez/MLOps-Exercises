"""Beshie configuration — single source of truth.

Loads from .env file (project root) first, then allows environment
variables to override. The .env file is gitignored; .env.example is
committed as a template.

All Genie-specific prefixes (GENIE_*) are replaced with BESHIE_*.
Wakeword, social media, and GitHub Pages fields are removed.
GitHub document-acquisition fields are added.

Usage:
    cfg = Config.load()
    print(cfg.openrouter_api_key)
    print(cfg.server_url)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
    _HAS_DOTENV = True
except ImportError:
    _HAS_DOTENV = False

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"


def _get(key: str, default: str = "") -> str:
    """Read a config value: env var wins, then .env file, then default."""
    val = os.environ.get(key)
    if val is not None and val != "":
        return val
    return default


@dataclass
class Config:
    # --- OpenRouter (LLM) ---
    openrouter_api_key: str = ""
    llm_model: str = "openai/gpt-4o-mini"
    llm_temperature: float = 0.6
    llm_max_tokens: int = 200

    # --- Model server (Mac) ---
    asr_model: str = "mlx-community/whisper-large-v3-turbo"
    tts_voice: str = "af_bella"
    tts_speed: float = 1.0
    server_port: int = 8300

    # --- Network ---
    server_url: str = ""

    # --- MCP Server ---
    mcp_port: int = 8301
    mcp_host: str = "127.0.0.1"

    # --- Audio ---
    mic_device: int | None = None
    speaker_device: int | None = None

    # --- VAD (Silero) ---
    vad_threshold: float = 0.5
    min_speech_ms: int = 400
    min_silence_ms: int = 600
    endpointing_ms: int = 1000

    # --- Identity ---
    assistant_name: str = "Beshie"
    project_creator: str = ""
    project_owner: str = ""
    llm_gateway: str = "OpenRouter"

    # --- LLM provider (M1-I): replaceable, env-configurable ---
    # "openrouter" (default) or any other value = OpenAI-compatible
    # endpoint (hosted provider or local model server) selected by
    # llm_base_url. Keys never live in source code.
    llm_provider: str = "openrouter"
    llm_base_url: str = ""            # e.g. http://127.0.0.1:1234/v1 (LM Studio)
    llm_api_key: str = ""             # for non-OpenRouter providers; falls
                                      # back to openrouter_api_key when empty

    # --- GitHub (document acquisition — primary) ---
    github_token: str = ""
    github_default_branch: str = "main"
    github_allowlist: str = ""          # comma-separated owner/repo
    github_max_download_mb: int = 500
    github_timeout: float = 30.0

    # --- WebSocket (future website interface) ---
    ws_port: int = 8302
    ws_host: str = "127.0.0.1"

    # --- Knowledge base ---
    kb_root: str = ""                   # defaults to <root>/knowledge_base
    kb_extracted: str = ""              # defaults to <kb_root>/extracted_assets

    # --- RAG (M1-H): store, embeddings, QA ---
    store_backend: str = "chroma"       # "chroma" (persistent) | "memory" (fallback)
    kb_persist_dir: str = ""            # defaults to <kb_root>/chroma
    kb_collection: str = "beshie_kb"
    embedding_provider: str = "onnx"    # "onnx" (semantic) | "hashing" (fallback/testing)
    embedding_model_path: str = ""      # optional local ONNX path (else auto-cache)
    qa_top_k: int = 5
    qa_min_score: float = 0.10          # below this => abstain (insufficient evidence)
    qa_max_context_chars: int = 4000
    qa_max_tokens: int = 400

    # --- Visual understanding (M1-F.3) ---
    vision_enabled: bool = True
    vision_model: str = "openai/gpt-4o-mini"
    vision_max_images: int = 8
    vision_max_dim: int = 1280

    # --- Derived ---
    @property
    def asr_url(self) -> str:
        return f"{self.server_url}/transcribe"

    @property
    def speak_url(self) -> str:
        return f"{self.server_url}/speak"

    @property
    def health_url(self) -> str:
        return f"{self.server_url}/health"

    @property
    def mcp_url(self) -> str:
        return f"http://{self.mcp_host}:{self.mcp_port}/mcp"

    @property
    def ws_url(self) -> str:
        return f"ws://{self.ws_host}:{self.ws_port}/ws"

    @property
    def kb_root_resolved(self) -> Path:
        if self.kb_root:
            return Path(self.kb_root)
        return ROOT / "knowledge_base"

    @property
    def kb_extracted_resolved(self) -> Path:
        if self.kb_extracted:
            return Path(self.kb_extracted)
        return self.kb_root_resolved / "extracted_assets"

    @property
    def kb_persist_resolved(self) -> Path:
        """Persistent ChromaDB directory (defaults to <kb_root>/chroma)."""
        if self.kb_persist_dir:
            return Path(self.kb_persist_dir)
        return self.kb_root_resolved / "chroma"

    # ------------------------------------------------------------------
    # Class factory
    # ------------------------------------------------------------------
    @classmethod
    def load(cls) -> "Config":
        """Load configuration from .env file + environment variables."""
        if _HAS_DOTENV and ENV_PATH.exists():
            load_dotenv(str(ENV_PATH), override=False)

        # Auto-detect LAN IP for server_url if not set
        url = _get("BESHIE_SERVER_URL", "")
        if not url:
            try:
                import socket
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.connect(("8.8.8.8", 1))
                lan_ip = s.getsockname()[0]
                s.close()
                port = int(_get("BESHIE_PORT", "8300"))
                url = f"http://{lan_ip}:{port}"
            except Exception:
                port = int(_get("BESHIE_PORT", "8300"))
                url = f"http://localhost:{port}"

        def _int(name: str, default: int) -> int:
            v = _get(name, "")
            return int(v) if v else default

        def _float(name: str, default: float) -> float:
            v = _get(name, "")
            return float(v) if v else default

        mic = _get("BESHIE_MIC_DEVICE", "")
        spk = _get("BESHIE_SPEAKER_DEVICE", "")

        return cls(
            openrouter_api_key=_get("OPENROUTER_API_KEY", ""),
            llm_model=_get("BESHIE_LLM_MODEL", "openai/gpt-4o-mini"),
            llm_temperature=_float("BESHIE_LLM_TEMPERATURE", 0.6),
            llm_max_tokens=_int("BESHIE_LLM_MAX_TOKENS", 200),
            asr_model=_get("BESHIE_ASR_MODEL", "mlx-community/whisper-large-v3-turbo"),
            tts_voice=_get("BESHIE_TTS_VOICE", "af_bella"),
            tts_speed=_float("BESHIE_TTS_SPEED", 1.0),
            server_port=_int("BESHIE_PORT", 8300),
            server_url=url,
            mcp_port=_int("BESHIE_MCP_PORT", 8301),
            mcp_host=_get("BESHIE_MCP_HOST", "127.0.0.1"),
            mic_device=int(mic) if mic else None,
            speaker_device=int(spk) if spk else None,
            vad_threshold=_float("BESHIE_VAD_THRESHOLD", 0.5),
            min_speech_ms=_int("BESHIE_MIN_SPEECH_MS", 400),
            min_silence_ms=_int("BESHIE_MIN_SILENCE_MS", 600),
            endpointing_ms=_int("BESHIE_ENDPOINTING_MS", 1000),
            assistant_name=_get("BESHIE_ASSISTANT_NAME", "Beshie"),
            project_creator=_get("BESHIE_PROJECT_CREATOR", ""),
            project_owner=_get("BESHIE_PROJECT_OWNER", ""),
            llm_gateway=_get("BESHIE_LLM_GATEWAY", "OpenRouter"),
            llm_provider=_get("BESHIE_LLM_PROVIDER", "openrouter").lower(),
            llm_base_url=_get("BESHIE_LLM_BASE_URL", ""),
            llm_api_key=_get("BESHIE_LLM_API_KEY", ""),
            github_token=_get("BESHIE_GITHUB_TOKEN", ""),
            github_default_branch=_get("BESHIE_GITHUB_BRANCH", "main"),
            github_allowlist=_get("BESHIE_AUTHORIZED_REPOS", ""),
            github_max_download_mb=_int("BESHIE_GITHUB_MAX_MB", 500),
            github_timeout=_float("BESHIE_GITHUB_TIMEOUT", 30.0),
            ws_port=_int("BESHIE_WS_PORT", 8302),
            ws_host=_get("BESHIE_WS_HOST", "127.0.0.1"),
            kb_root=_get("BESHIE_KB_ROOT", ""),
            kb_extracted=_get("BESHIE_KB_EXTRACTED", ""),
            store_backend=_get("BESHIE_STORE_BACKEND", "chroma").lower(),
            kb_persist_dir=_get("BESHIE_KB_PERSIST_DIR", ""),
            kb_collection=_get("BESHIE_KB_COLLECTION", "beshie_kb"),
            embedding_provider=_get("BESHIE_EMBEDDING_PROVIDER", "onnx").lower(),
            embedding_model_path=_get("BESHIE_EMBEDDING_MODEL_PATH", ""),
            qa_top_k=_int("BESHIE_QA_TOP_K", 5),
            qa_min_score=_float("BESHIE_QA_MIN_SCORE", 0.10),
            qa_max_context_chars=_int("BESHIE_QA_MAX_CONTEXT_CHARS", 4000),
            qa_max_tokens=_int("BESHIE_QA_MAX_TOKENS", 400),
            vision_enabled=_get("BESHIE_VISION_ENABLED", "true").lower() not in ("0", "false", "no", "off"),
            vision_model=_get("BESHIE_VISION_MODEL", "openai/gpt-4o-mini"),
            vision_max_images=_int("BESHIE_VISION_MAX_IMAGES", 8),
            vision_max_dim=_int("BESHIE_VISION_MAX_DIM", 1280),
        )

    def validate(self) -> list[str]:
        """Return a list of configuration problems (empty = OK)."""
        problems: list[str] = []
        provider = (self.llm_provider or "openrouter").lower()
        if provider == "openrouter":
            if not self.openrouter_api_key:
                problems.append("OPENROUTER_API_KEY is not set")
        else:
            # Non-OpenRouter provider: needs a base URL and some key
            # (llm_api_key, or the OpenRouter key as fallback).
            if not self.llm_base_url:
                problems.append(
                    f"BESHIE_LLM_BASE_URL is not set (required for provider '{provider}')"
                )
            if not (self.llm_api_key or self.openrouter_api_key):
                problems.append(
                    "No LLM API key is set (BESHIE_LLM_API_KEY or OPENROUTER_API_KEY)"
                )
        if not self.server_url:
            problems.append("BESHIE_SERVER_URL is not set and auto-detection failed")
        return problems
