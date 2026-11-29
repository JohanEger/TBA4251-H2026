"""Load configuration and secrets.

Configuration lives in config/config.yaml and secrets in a .env file (git-ignored).
Paths in the config are relative to the project root, so scripts work regardless of where they're executed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"

@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]

    def path(self, key: str) -> Path:
        """Absolute path for an entry in the config file."""
        try:
            return PROJECT_ROOT / self.raw["paths"][key]
        except KeyError:
            raise KeyError(f"No path named '{key}' under 'paths:' in config.yaml") from None

    def __getitem__(self, key: str) -> Any:
        """Get a value from the config file."""
        try:
            return self.raw[key]
        except KeyError:
            raise KeyError(f"Key '{key}' not found in config file.") from None

def load_config(config_path: Path | str = DEFAULT_CONFIG) -> Config:
    """Load configuration from a YAML file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, encoding="utf-8") as f:
        return Config(yaml.safe_load(f))

def building_id_field() -> str:
    """Name of the building ID column, from `sefrak.building_id_field` in config.yaml."""
    return load_config()["sefrak"]["building_id_field"]

def get_secret(name: str) -> str:
    """Read a secret from .env or the environment, failing clearly if it is missing."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Secret '{name}' not found in .env or environment variables. Copy .env.example to .env and fill in the required secrets.")
    return value
