"""
App configuration module.
Imports and re-exports configuration from root config.py,
and defines benchmark latency constraints.
"""

import os
import sys
from pathlib import Path

# Ensure root workspace directory is in sys.path
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

# Re-export all settings from root config
from config import *

import config

# Eval runner / benchmark compatibility exports
LATENCY_BUDGET_MS = float(os.getenv("LATENCY_BUDGET_MS", "50.0"))
GENERATION_BACKEND = os.getenv("GENERATION_BACKEND", "openai" if (os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")) else "local")
LOCAL_GENERATION_MODEL = getattr(config, "LOCAL_SLM_MODEL_PATH", "Qwen/Qwen2.5-0.5B-Instruct")
GENERATION_MODEL = getattr(config, "LLM_MODEL", "llama-3.3-70b-versatile")
CHUNK_SIZE = 64
CHUNK_OVERLAP = 15

