"""
config.py — Load OPENROUTER_API_KEY from .env (or environment variable).
Import this module before any OpenRouter call to guarantee the key is available.
"""

import os

OPENROUTER_API_KEY: str = os.environ.get("OPENROUTER_API_KEY", "")

if not OPENROUTER_API_KEY:
    _env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(_env_path):
        with open(_env_path, "r", encoding="utf-8") as _f:
            for _line in _f:
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _key, _val = _line.split("=", 1)
                    _key = _key.strip()
                    _val = _val.strip().strip('"').strip("'")
                    os.environ[_key] = _val
                    if _key == "OPENROUTER_API_KEY":
                        OPENROUTER_API_KEY = _val
