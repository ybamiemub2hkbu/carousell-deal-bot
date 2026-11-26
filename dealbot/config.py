"""Central configuration. Secrets come from environment variables, never from code.

Keys are read from keys/.env first, then .env in the project root (both git-ignored).
Real environment variables always win over the files. `_env("NAME")` takes the NAME of a
variable, not the secret itself.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
ENV_FILES = (ROOT / "keys" / ".env", ROOT / ".env")


def parse_env_file(path: Path) -> dict[str, str]:
    """Minimal KEY=VALUE parser: comments, `export `, quotes, BOM and CRLF are handled."""
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, _, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name:
            values[name] = value
    return values


def load_env_files(paths: tuple = ENV_FILES) -> list[Path]:
    """Load files in order; an already-set, non-empty variable is never overwritten."""
    loaded: list[Path] = []
    for path in paths:
        if path.is_file():
            for name, value in parse_env_file(path).items():
                if value and not os.environ.get(name):
                    os.environ[name] = value
            loaded.append(path)
    return loaded


LOADED_ENV_FILES = load_env_files()


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default)


def _int_set(text: str) -> frozenset[int]:
    return frozenset(int(x) for x in text.replace(";", ",").split(",") if x.strip().lstrip("-").isdigit())


def _env_first(*names: str) -> str:
    """First non-empty value among several accepted variable names."""
    for name in names:
        value = os.getenv(name, "")
        if value:
            return value
    return ""


@dataclass(frozen=True)
class Settings:
    apify_token: str = field(default_factory=lambda: _env("APIFY_TOKEN"))
    apify_actor: str = field(default_factory=lambda: _env("APIFY_ACTOR", "silentflow/carousell-scraper"))
    # Hard ceiling for ONE Apify run, in USD. Protects a small credit balance from a typo in maxItems.
    apify_max_charge_usd: float = field(default_factory=lambda: float(_env("APIFY_MAX_CHARGE_USD", "2.5")))
    deepinfra_key: str = field(default_factory=lambda: _env_first("DEEPINFRA_TOKEN", "DEEPINFRA_API_KEY"))
    # Non-reasoning instruct model: predictable output length, strong on Chinese text in listings/photos.
    vlm_model: str = field(default_factory=lambda: _env("VLM_MODEL", "Qwen/Qwen3-VL-30B-A3B-Instruct"))
    vlm_base_url: str = "https://api.deepinfra.com/v1/openai"
    # Headroom matters if you switch to a reasoning model (e.g. Ling-3.0-flash-VL), or the JSON is cut off.
    vlm_max_tokens: int = field(default_factory=lambda: int(_env("VLM_MAX_TOKENS", "1200")))
    telegram_token: str = field(default_factory=lambda: _env("TELEGRAM_BOT_TOKEN"))
    db_path: Path = field(default_factory=lambda: Path(_env("DB_PATH", str(DATA_DIR / "dealbot.sqlite"))))
    # --- bot and spend guards. Every live check spends Apify credit, so the defaults are deliberately tight.
    allowed_chat_ids: frozenset = field(default_factory=lambda: _int_set(_env("ALLOWED_CHAT_IDS")))
    schedule_enabled: bool = field(default_factory=lambda: _env("SCHEDULE_ENABLED", "0").lower() in ("1", "true", "yes"))
    check_interval_min: int = field(default_factory=lambda: int(_env("CHECK_INTERVAL_MIN", "1440")))
    check_cooldown_sec: int = field(default_factory=lambda: int(_env("CHECK_COOLDOWN_SEC", "300")))
    max_watches_per_chat: int = field(default_factory=lambda: int(_env("MAX_WATCHES_PER_CHAT", "3")))
    check_max_items: int = field(default_factory=lambda: int(_env("CHECK_MAX_ITEMS", "30")))
    daily_item_budget: int = field(default_factory=lambda: int(_env("DAILY_ITEM_BUDGET", "150")))
    replay_file: str = field(default_factory=lambda: _env("REPLAY_FILE"))


settings = Settings()
