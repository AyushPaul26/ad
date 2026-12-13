"""Runtime configuration and path management for AdVerdict."""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"


@dataclass(frozen=True)
class RuntimeConfig:
    """Immutable runtime settings loaded from environment variables and CLI flags."""

    repo_root: Path
    dataset_dir: Path
    code_root: Path
    runs_dir: Path
    cache_dir: Path
    provider: str
    model: str
    vision_model: str
    base_url: str
    max_budget_usd: Decimal
    timeout_seconds: float
    max_retries: int
    concurrency: int
    media_inspection: str
    vision_provider: str = "gemini"
    ollama_num_ctx: int = 6144
    ollama_num_predict: int = 1200
    ollama_think: bool = False
    ollama_keep_alive: str = "30m"

    def _provider_has_key(self, prov: str) -> bool:
        p = prov.lower()
        if p == "ollama":
            return True
        if p == "gemini":
            return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        if p in ("openai", "openai_compatible"):
            return bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY"))
        if p == "anthropic":
            return bool(os.environ.get("ANTHROPIC_API_KEY"))
        return False

    def has_provider_credentials(self) -> bool:
        """Check whether credentials exist for the configured provider without exposing values."""
        return self._provider_has_key(self.provider)

    def has_vision_credentials(self) -> bool:
        """Check whether credentials exist for the configured vision provider."""
        return self._provider_has_key(self.vision_provider)

    def credential_env_hint(self) -> str:
        """Return the expected environment variable name(s) for the configured provider."""
        p = self.provider.lower()
        if p == "ollama":
            return "No API key required (local Ollama)"
        if p == "gemini":
            return "GEMINI_API_KEY (or GOOGLE_API_KEY)"
        if p in ("openai", "openai_compatible"):
            return "OPENAI_API_KEY"
        if p == "anthropic":
            return "ANTHROPIC_API_KEY"
        return "provider API key"


def load_config(
    *,
    repo_root: Path | None = None,
    provider: str | None = None,
    model: str | None = None,
    vision_provider: str | None = None,
    vision_model: str | None = None,
    load_env_file: bool = True,
) -> RuntimeConfig:
    """Load runtime configuration from optional code/.env and environment variables."""
    root = (repo_root or REPO_ROOT).resolve()
    code_dir = root / "code"
    env_file = code_dir / ".env"
    if load_env_file and env_file.is_file():
        load_dotenv(env_file, override=False)

    prov = (provider or os.environ.get("ADVERDICT_PROVIDER") or "gemini").strip()
    mdl = (model or os.environ.get("ADVERDICT_MODEL") or "gemini-3.8-flash").strip()
    vis_prov = (vision_provider or os.environ.get("ADVERDICT_VISION_PROVIDER") or prov).strip()
    vis_env = os.environ.get("ADVERDICT_VISION_MODEL")
    if vision_model:
        vis = vision_model.strip()
    elif vis_env and vis_prov.lower() != prov.lower():
        vis = vis_env.strip()
    elif model and vis_prov.lower() == prov.lower():
        vis = mdl
    elif vis_env:
        vis = vis_env.strip()
    else:
        vis = mdl if vis_prov.lower() == prov.lower() else "gemini-3.1-flash-lite"

    base_url = (os.environ.get("ADVERDICT_BASE_URL") or "").strip()
    max_budget = Decimal(os.environ.get("ADVERDICT_MAX_BUDGET_USD") or "0.00")
    timeout = float(os.environ.get("ADVERDICT_TIMEOUT_SECONDS") or "60")
    retries = int(os.environ.get("ADVERDICT_MAX_RETRIES") or "3")
    concurrency = int(os.environ.get("ADVERDICT_CONCURRENCY") or "2")
    media_mode = (os.environ.get("ADVERDICT_MEDIA_INSPECTION") or "auto").strip()
    num_ctx = int(os.environ.get("ADVERDICT_OLLAMA_NUM_CTX") or "6144")
    num_predict = int(os.environ.get("ADVERDICT_OLLAMA_NUM_PREDICT") or "1200")
    think = (os.environ.get("ADVERDICT_OLLAMA_THINK") or "false").strip().lower() in ("1", "true", "yes")
    keep_alive = (os.environ.get("ADVERDICT_OLLAMA_KEEP_ALIVE") or "30m").strip()

    return RuntimeConfig(
        repo_root=root,
        dataset_dir=root / "dataset",
        code_root=code_dir,
        runs_dir=code_dir / "runs",
        cache_dir=code_dir / "cache",
        provider=prov,
        model=mdl,
        vision_provider=vis_prov,
        vision_model=vis,
        base_url=base_url,
        max_budget_usd=max_budget,
        timeout_seconds=timeout,
        max_retries=retries,
        concurrency=concurrency,
        media_inspection=media_mode,
        ollama_num_ctx=num_ctx,
        ollama_num_predict=num_predict,
        ollama_think=think,
        ollama_keep_alive=keep_alive,
    )
